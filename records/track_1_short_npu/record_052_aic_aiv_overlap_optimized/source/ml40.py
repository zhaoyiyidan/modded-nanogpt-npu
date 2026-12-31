"""Contiguous MLP activation panels. No pack/unpack kernel in the measured path."""
import torch,torch_npu
from functools import lru_cache
from epilogues import symbol,compatible
from rowlib import rw
from overlap import fork
_up=symbol('ml40up',4,3)
_down=symbol('ml40down',4,3)
_dw=symbol('ml40dw',4,2)
_dx=symbol('ml40mat',3,5)
_dw49=symbol('ml49',4,3)
def address(m,buf):
    assert m in (8192,16384,24576,32768,49152) and buf.ndim==2 and buf.size(0)==12
    assert compatible(buf) and buf.size(1)>=m*256 and buf.size(1)%128==0
    return buf.size(1)

def up(x,w,extra=0,mode=0,r=None):
    m=x.size(1)
    assert x.shape==(1,m,768) and w.shape==(3072,768)
    assert x.device==w.device and compatible(x) and compatible(w)
    assert extra>=0 and extra%128==0 and extra<=262144
    assert (mode in (0,1) if r is None else mode in (4,5,6,7))
    out=x.new_empty((12,m*256+extra))
    pitch=address(m,out)
    if r is None:r=torch.empty_like(out)
    assert r.device==x.device and r.shape==out.shape and address(m,r)==pitch
    _up(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),r.data_ptr(),out.data_ptr(),
        m,pitch,mode)
    return out,r

def dense(buf,m):
    # For correctness checks only.
    address(m,buf)
    return buf[:,:m*256].reshape(12,m,256).transpose(0,1).contiguous().reshape(1,m,3072)

def check_weight(w,buf):
    assert w.shape==(3072,768) and w.device==buf.device and w.dtype==buf.dtype
    fmt=torch_npu.get_npu_format(w)
    assert fmt==29 or compatible(w)
    return int(fmt==29)

def down(p,w,h):
    m=h.size(1)
    pitch=address(m,p)
    assert h.shape==(1,m,768) and compatible(h) and h.device==p.device
    out=torch.empty_like(h)
    _down(torch.npu.current_stream().npu_stream,24,p.data_ptr(),w.data_ptr(),h.data_ptr(),out.data_ptr(),
          m,pitch,check_weight(w,p))
    return out

@lru_cache(maxsize=1)
def local_kernel():
    return symbol('ml46',4,3)

def dw(p,g,local=False):
    m=g.size(1)
    pitch=address(m,p)
    assert g.shape==(1,m,768) and compatible(g) and g.device==p.device
    if local:
        assert m==32768
        from ml49 import dw as dw49
        return dw49(p, g, 7)
    # The 24576-token slab is also covered by ml49.  Keep the same panel
    # layout as ml40 and use the validated two-tile schedule.
    if m==24576:
        tmp=g.new_empty((24,3072,768),dtype=torch.float32)
        out=g.new_empty((3072,768))
        _dw49(torch.npu.current_stream().npu_stream,24,p.data_ptr(),g.data_ptr(),tmp.data_ptr(),out.data_ptr(),m,pitch,int(__import__("os").environ.get("R50_ML49_MODE","7")))
        return out
    tmp=None if m==16384 else g.new_empty((25,3072,768),dtype=torch.float32)
    out=g.new_empty((3072,768))
    _dw(torch.npu.current_stream().npu_stream,24,p.data_ptr(),g.data_ptr(),None if tmp is None else tmp.data_ptr(),
        out.data_ptr(),m,pitch)
    return out

def dx(p,w,h,s,skip):
    m=h.size(1)
    pitch=address(m,p)
    nz=check_weight(w,p)
    assert h.shape==skip.shape==(1,m,768) and compatible(h) and compatible(skip)
    assert h.device==p.device==s.device==skip.device
    assert s.is_contiguous() and s.dtype==torch.float32 and s.numel()==m
    tile=4096 if m==16384 else 8192
    main,side=fork(p.device)
    tmp=torch.empty_like(h)
    x0,w0,h0,t0,s0,g0=[q.data_ptr() for q in (p,w,h,tmp,s,skip)]
    for i in range(0,m,tile):
        off=i*1536
        _dx(main.npu_stream,24,x0+i*512,w0,t0+off,tile,pitch,m,i,nz)
        side.wait_stream(main)
        rw(side.npu_stream,48,h0+off,t0+off,g0+off,s0+i*4,t0+off,tile,3)
    main.wait_stream(side)
    return tmp

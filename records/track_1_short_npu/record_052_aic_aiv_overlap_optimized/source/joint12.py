"""Compact scalar gradients, matching the BF16 CANN reduction tree.

On short batches the matching dW algorithm is Cube-only, so the vector
kernel is a separate stream. For larger shapes, AIVs perform the residual
derivative between reduction waves of the original ml8 Cube mainloop.
"""
import torch,torch_npu
from ml4weight import weight_grad
from epilogues import symbol,compatible
from overlap import fork
_op=symbol('joint12',18,2)

def finish(pa,pb,a,b,m):
    assert pa.dtype==pb.dtype==torch.float32 and pa.numel()==pb.numel()==m*768//8192
    da,db=torch.empty_like(a),torch.empty_like(b)
    _op(torch.npu.current_stream().npu_stream,2,pa.data_ptr(),pb.data_ptr(),da.data_ptr(),db.data_ptr(),
        *([None]*14),m,8)
    return da,db

def probe(x):
    m=x.size(1)
    assert m in (16384,24576,32768,49152) and x.shape==(1,m,768) and compatible(x)
    pa=x.new_empty(m*768//8192,dtype=torch.float32)
    _op(torch.npu.current_stream().npu_stream,48,x.data_ptr(),None,pa.data_ptr(),None,*([None]*14),m,9)
    return pa

def fused(dz,n,h,dn,ds,skip,inv,x,z,a,b,prev,mode,raw=False):
    m=x.size(1)
    assert m in (16384,24576,32768,49152)
    assert x.shape==z.shape==n.shape==dn.shape==h.shape==skip.shape==(1,m,768)
    assert dz.shape==(m,2304) and ds.shape==(1,m,12) and inv.shape==(1,m,1)
    assert inv.dtype==torch.float32 and inv.device==x.device and inv.is_contiguous()
    assert a.dtype==b.dtype==x.dtype and a.numel()==b.numel()==1
    assert all(compatible(v) and v.device==x.device for v in (dz,n,h,dn,ds,skip,x,z))
    assert prev is None or (compatible(prev) and prev.device==x.device and prev.shape==x.shape)
    assert 0<=mode<12
    dx,base=torch.empty_like(x),torch.empty_like(x)
    pa=x.new_empty(m*768//8192,dtype=torch.float32)
    pb=torch.empty_like(pa)
    args=[v.data_ptr() if v is not None else None for v in (h,dn,skip,inv,x,z,a,b,prev,dx,base,pa,pb)]
    main=torch.npu.current_stream()
    if mode<4:
        assert m!=16384
        tmp=x.new_empty((25,2304,768),dtype=torch.float32)
        dw=x.new_empty((2304,768))
        _op(main.npu_stream,24,dz.data_ptr(),n.data_ptr(),tmp.data_ptr(),dw.data_ptr(),
            *args,ds.data_ptr(),m,mode)
    else:
        assert mode<12
        if mode<8:
            _,side=fork(x.device)
            side.wait_stream(main)
        else:side=main
        _op(side.npu_stream,48,None,None,None,None,*args,ds.data_ptr(),m,4+mode%4)
        dw=weight_grad(dz,n)
        if side is not main:main.wait_stream(side)
    if raw:return dx,base,pa,pb,dw
    da,db=finish(pa,pb,a,b,m)
    return dx,base,da,db,dw

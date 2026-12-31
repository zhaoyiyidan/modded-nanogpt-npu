"""QKV output epilogue on the saved BF16 projection."""
from epilogues import symbol,compatible
import torch,torch_npu
from overlap import fork
from av4mat import op as mm
op=symbol('aq6',10,2)
qr=symbol('qr6',8,4)
def mixed(x,w,c,s,ve,mode):
    m=x.size(1)
    assert m in (16384,24576,32768,49152) and x.shape==(1,m,768) and w.shape==(2304,768)
    assert c.shape==s.shape and c.size(0)>=m and c.size(1)==128
    assert all(compatible(v) and v.device==x.device for v in (x,w,c,s))
    assert ve is None or (compatible(ve) and ve.numel()==m*768 and ve.device==x.device)
    assert mode in range(8)
    z=x.new_empty((m,2304))
    q,k,v=[x.new_empty((1,m,6,128)) for _ in range(3)]
    stat=x.new_empty((m//8,2,3,8,2),dtype=torch.float32)
    op(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),z.data_ptr(),c.data_ptr(),s.data_ptr(),
        ve.data_ptr() if ve is not None else None,q.data_ptr(),k.data_ptr(),v.data_ptr(),stat.data_ptr(),m,mode)
    return z,stat,q,k,v

_reuse=False
_counts=None
def use_pair(choose,counts=None):
    global _reuse,_counts
    _reuse,_counts=choose,counts

def restore(z,w,c,s,st,dq,dk,dv,shift,tile=4096):
    m=z.size(0)
    if _reuse and m in (16384,24576,32768,49152) and not shift:
        from qr16 import restore as paired
        if _counts is not None:_counts['qr16']+=1
        return paired(z,w,c,s,st,dq,dk,dv,False,8192 if m==49152 else 4096,1)
    assert m in (16384,24576,32768,49152) and z.shape==(m,2304) and tile%256==m%tile==0
    assert w.shape==(2304,768) and torch_npu.get_npu_format(w)==29
    assert st.shape==(m//8,2,3,8,2) and st.is_contiguous() and st.dtype==torch.float32
    assert dq.shape==dk.shape==dv.shape==(1,m,6,128)
    assert all(compatible(v) and v.device==z.device for v in (z,c,s,dq,dk,dv))
    assert st.device==z.device==w.device and w.dtype==z.dtype
    dz=torch.empty_like(z)
    dx=z.new_empty((1,m,768))
    main,side=fork(z.device)
    side.wait_stream(main)
    z0,c0,s0,q0,k0,v0,st0,d0,w0,y0=[a.data_ptr() for a in (z,c,s,dq,dk,dv,st,dz,w,dx)]
    for i in range(0,m,tile):
        o=i*1536
        qr(side.npu_stream,48,z0+3*o,c0+i*256,s0+i*256,q0+o,k0+o,v0+o,st0+i*48,d0+3*o,tile,i,m,int(shift))
        main.wait_stream(side)
        mm(main.npu_stream,24,d0+3*o,w0,y0+o,tile,2304,m,i,3)
    return dz,dx

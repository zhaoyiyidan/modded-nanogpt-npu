"""Record 50 QKV dW alongside gate, RMS and residual derivatives.

On short batches the matching dW algorithm is Cube-only, so the vector
kernel is a separate stream. For larger shapes, AIVs perform the residual
derivative between reduction waves of the original ml8 Cube mainloop.
"""
import torch,torch_npu
from ml4weight import weight_grad
from epilogues import symbol,compatible
from overlap import fork
from av4rr import op as old
from gatepath import add_slice
_op=symbol('joint10',18,2)

def fused(dz,n,h,dn,ds,skip,inv,x,z,a,b,prev,mode,raw=False):
    m=x.size(1)
    assert m in (16384,24576,32768,49152)
    assert x.shape==z.shape==n.shape==dn.shape==h.shape==skip.shape==(1,m,768)
    assert dz.shape==(m,2304) and ds.shape==(1,m,12) and inv.shape==(1,m,1)
    assert inv.dtype==torch.float32 and inv.device==x.device and inv.is_contiguous()
    assert a.dtype==b.dtype==x.dtype and a.numel()==b.numel()==1
    assert all(compatible(v) and v.device==x.device for v in (dz,n,h,dn,ds,skip,x,z))
    assert prev is None or (compatible(prev) and prev.device==x.device and prev.shape==x.shape)
    dx,base,pa,pb=[torch.empty_like(x) for _ in range(4)]
    args=[v.data_ptr() if v is not None else None for v in (h,dn,skip,inv,x,z,a,b,prev,dx,base,pa,pb)]
    main=torch.npu.current_stream()
    if mode<0:
        dw=weight_grad(dz,n)
        add_slice(dn,ds)
        old(main.npu_stream,48,*args,m)
    elif mode<4:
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
    return dx,base,pa.sum((0,1,2)).reshape_as(a),pb.sum((0,1,2)).reshape_as(b),dw

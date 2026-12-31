"""Compute exact dX in token chunks using the original full-size reduction order."""
import torch,torch_npu
from epilogues import symbol,compatible
from qrot import op as qr
from overlap import fork
op=symbol('av4mat',3,5)
def run(x,w,mode=0,first=0,m=None,out=None,stream=None):
    k=x.size(-1)
    r=x.numel()//k
    if m is None:m=r
    assert m in (16384,32768,49152) and k in (2304,3072)
    assert first%256==r%256==0 and 0<=first<first+r<=m and 0<=mode<8
    assert x.shape==(r,k) and w.shape==(k,768) and compatible(x)
    assert w.dtype==x.dtype and w.device==x.device
    assert (torch_npu.get_npu_format(w)==29 if mode%2 else compatible(w))
    y=x.new_empty((r,768)) if out is None else out
    assert y.shape==(r,768) and y.device==x.device and compatible(y)
    stream=stream if stream is not None else torch.npu.current_stream()
    op(stream.npu_stream,24,x.data_ptr(),w.data_ptr(),y.data_ptr(),r,k,m,first,mode)
    return y

def rotate_grad(z,w,c,s,stats,dq,dk,dv,mode):
    m=z.size(0)
    tile=stats.shape[2]
    assert m in (16384,32768,49152) and z.shape==(m,2304) and tile%256==0 and m%tile==0
    assert w.shape==(2304,768) and (torch_npu.get_npu_format(w)==29 if mode%2 else compatible(w))
    assert stats.shape==(m//tile,2,tile,6,1)
    assert all(compatible(v) for v in (z,c,s,dq,dk,dv))
    dz=torch.empty_like(z)
    dx=z.new_empty((m,768))
    main,side=fork(z.device)
    side.wait_stream(main)
    z0,c0,s0,q0,k0,v0,st0,d0,w0,y0=[a.data_ptr() for a in (z,c,s,dq,dk,dv,stats,dz,w,dx)]
    for i in range(0,m,tile):
        o=i*1536
        qr(side.npu_stream,48,z0+3*o,c0+i*256,s0+i*256,q0+o,k0+o,v0+o,st0+i*48,d0+3*o,tile,2)
        main.wait_stream(side)
        op(main.npu_stream,24,d0+3*o,w0,y0+o,tile,2304,m,i,mode)
    return dz,dx.view(1,m,768)


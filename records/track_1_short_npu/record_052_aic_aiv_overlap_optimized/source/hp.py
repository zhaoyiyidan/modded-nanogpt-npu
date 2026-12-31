"""Overlap cross-entropy gradient writeout with one adjoint at a time.
No whole-logit layout conversion. A slab in the packed buffer has shape [T,pitch].
"""
import torch, torch_npu
from epilogues import symbol
from h4 import matrix,nz,P
from padhead import V,padded
from overlap import fork
import torch.nn.functional as F
emit=symbol('hpgrad',5,5)
def plain(g,z,y,s,x,w):
    m=x.numel()//768
    d=padded(g,z,y,s)
    wp=F.pad(w,(0,0,0,128))
    if m!=16384:wp=nz(wp)
    xx=x.new_empty((m,768))
    xx.copy_(x.view(m,768))
    xn=nz(xx)
    return d,d@wp,(d.T@xn)[:V]
def run(g,z,y,s,x,w,pitch=1024,tile=4096,axis=0,dwid=11,return_d=False):
    m=y.numel()
    assert z.shape==(m,V) and m in (16384,24576,32768,49152) and x.numel()==m*768 and w.shape==(V,768)
    assert g.numel()==1 and y.dtype==torch.int64 and s.dtype==torch.float32 and s.numel()==m
    assert all(t.is_contiguous() and t.dtype==torch.bfloat16 and t.device==x.device for t in (g,z,x,w))
    assert pitch in (256,512,1024,2048,4096,8192) and axis in (0,1,2)
    assert (axis==0 and tile%pitch==0 and tile<=8192 or axis>=1 and m%tile==0 and tile%2048==0)
    assert m!=16384
    main,side=fork(z.device)
    d=z.new_empty(((P+pitch-1)//pitch,m,pitch))
    dx=x.new_empty((m,768))
    dw=w.new_empty((P,768))
    zn,yn,sn,gn,dn=map(torch.Tensor.data_ptr,(z,y,s,g,d))
    xx=x.new_empty((m,768))
    wp=F.pad(w,(0,0,0,128))
    if m!=16384:wp=nz(wp)
    xx.copy_(x.view(m,768))
    xn=nz(xx)
    side.wait_stream(main)
    limit=m if axis else P
    for i in range(0,limit,tile):
        end=min(limit,i+tile)
        emit(side.npu_stream,48,zn,yn,sn,gn,dn,m,pitch,i,end,axis)
        main.wait_stream(side)
        if axis==0:matrix(d,xn,m,dwid,i,end,dw,main)
        else:matrix(d,wp,m,7 if axis==2 else 0,i,end,dx,main)
    if axis:matrix(d,xn,m,dwid,0,P,dw,main)
    elif m!=16384:matrix(d,wp,m,4,0,m,dx,main)
    else:
        raise ValueError('short dX requires native split K')
    return (d,dx,dw[:V]) if return_d else (dx.view_as(x),dw[:V])

class Head(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile):
        from phead import project
        loss,s,z=project(x,w,y,tile)
        ctx.save_for_backward(x,w,y,s,z)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        dx,dw=run(g.contiguous(),z,y,s,x,w,1024,2048,0,11)
        return dx,dw,None,None

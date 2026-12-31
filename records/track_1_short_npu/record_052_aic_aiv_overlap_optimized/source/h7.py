"""Stream dZ by vocabulary slabs and schedule dW as soon as its slab is complete."""
import torch
import torch_npu
import torch.nn.functional as F
from epilogues import symbol,compatible
from h4 import P,matrix,nz
from padhead import V
from overlap import fork
from hp import emit
rows=symbol('h7grad',5,4)
widths=(2048,2048,2048,1024,1024,1024,4096,4096,512,512)
def run(g,z,y,s,x,w,op=4,dwid=11,pitch=None,return_d=False):
    m=y.numel()
    flat=(m==16384)
    assert m in (16384,24576,32768,49152) and w.shape==(V,768) and z.shape==(m,V)
    assert x.numel()==m*768 and g.numel()==1 and y.shape==s.shape==(m,)
    assert all(compatible(a) and a.device==x.device for a in (x,w))
    assert all(t.dtype==x.dtype and t.device==x.device and t.is_contiguous() for t in (z,g))
    assert torch_npu.get_npu_format(z)==2
    assert y.dtype==torch.int64 and s.dtype==torch.float32
    assert y.device==s.device==x.device and s.is_contiguous() and y.is_contiguous()
    assert -4<=op<20 and dwid in (10,11,12,13,14,15)
    tile=widths[op%10] if op>=0 else 512<<(-op)
    if pitch is None:pitch=min(1024,tile)
    assert pitch%256==0 and tile%pitch==0 and pitch>=256
    if flat:pitch=P
    main,side=fork(z.device)
    d=z.new_empty((m,P) if flat else ((P+pitch-1)//pitch,m,pitch))
    dw=w.new_empty((P,768))
    xx=x.new_empty((m,768))
    xx.copy_(x.reshape(m,768))
    xn=nz(xx)
    wp=F.pad(w,(0,0,0,128))
    if not flat:wp=nz(wp)
    zn,yn,sn,gn,dn=map(torch.Tensor.data_ptr,(z,y,s,g,d))
    side.wait_stream(main)
    for i in range(0,P,tile):
        end=min(i+tile,P)
        if op>=0 and i+tile<=V:
            rows(side.npu_stream,48,zn,yn,sn,gn,dn,m,pitch,i,op)
        else:
            # hpgrad writes the start of a flat row, or a complete slab.
            emit(side.npu_stream,48,zn,yn,sn,gn,dn+(2*i if flat else 0),m,pitch,i,end,0)
        main.wait_stream(side)
        matrix(d,xn,m,dwid,i,end,dw,main)
    dx=d@wp if flat else matrix(d,wp,m,4,0,m)
    if return_d:return d,dx,dw[:V]
    return dx.view_as(x),dw[:V]

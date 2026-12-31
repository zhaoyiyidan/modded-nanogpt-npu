"""Stream dZ by vocabulary slabs and schedule dW as soon as its slab is complete."""
import torch
import torch_npu
import torch.nn.functional as F
from epilogues import symbol,compatible
from h4 import P,matrix,nz
from padhead import V
from overlap import fork
from hp import emit
rows=symbol('h33grad',5,4)
backend=symbol('h21gemm',3,5)
widths=(2048,2048,2048,1024,1024,1024,4096,4096,512,512)
def run(g,z,y,s,x,w,op=14,dwid=8,pitch=1024,return_d=False,dxid=0,depth=0):
    m=y.numel()
    flat=(m==16384)
    assert m in (16384,24576,32768,49152) and w.shape==(V,768) and z.shape==(m,V)
    assert x.numel()==m*768 and g.numel()==1 and y.shape==s.shape==(m,)
    assert all(compatible(a) and a.device==x.device for a in (x,w))
    assert all(t.dtype==x.dtype and t.device==x.device and t.is_contiguous() for t in (z,g))
    assert torch_npu.get_npu_format(z)==2
    assert y.dtype==torch.int64 and s.dtype==torch.float32
    assert y.device==s.device==x.device and s.is_contiguous() and y.is_contiguous()
    assert op//10 in (1,3,4,5) and op%10 in (0,3,4,5,8) and dwid in range(8,24) and dxid in range(8) and depth in (0,1,2,3,4,8)
    tile=widths[op%10]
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
    done=[None]*depth
    for i in range(0,P,tile):
        if depth:
            j=(i//tile)%depth
            if done[j] is not None:side.wait_event(done[j])
        end=min(i+tile,P)
        if i+tile<=V:
            rows(side.npu_stream,48,zn,yn,sn,gn,dn,m,pitch,i,op)
        else:
            # hpgrad writes the start of a flat row, or a complete slab.
            emit(side.npu_stream,48,zn,yn,sn,gn,dn+(2*i if flat else 0),m,pitch,i,end,0)
        main.wait_stream(side)
        backend(main.npu_stream,24,dn,xn.data_ptr(),dw.data_ptr(),m,pitch,i,end,dwid)
        if depth:done[j]=main.record_event()
    if flat:
        dx=d@wp
    else:
        dx=x.new_empty((m,768))
        backend(main.npu_stream,24,dn,wp.data_ptr(),dx.data_ptr(),m,pitch,0,m,dxid)
    if return_d:return d,dx,dw[:V]
    return dx.view_as(x),dw[:V]

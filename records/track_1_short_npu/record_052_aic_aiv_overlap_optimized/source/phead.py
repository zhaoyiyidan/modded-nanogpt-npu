"""Token-chunked overlap of the vocabulary projection and training CE.
The main stream owns all large storage. It joins the vector stream before
releasing anything. All offsets are byte addresses for contiguous ND storage.
"""
import torch, torch_npu
from epilogues import symbol, compatible
from ce_ops import ce,backward
op=symbol('pce',6,2)
V=50304
def suitable(x,w,y):
    t=y.numel()
    return t in (16384,24576,32768,49152) and x.shape[-1]==768 and x.numel()==768*t and w.shape==(V,768) and (
        compatible(x) and compatible(w) and y.shape==(t,) and y.dtype==torch.int64 and y.device==x.device
        and y.is_contiguous() and w.device==x.device)
_streams={}
def project(x,w,y,tile=4096,overlap=True,upstream=None):
    assert suitable(x,w,y)
    t=y.numel()
    x=x.view(t,768)
    main=torch.npu.current_stream()
    if overlap:
        if x.device not in _streams:_streams[x.device]=torch.npu.Stream()
        side=_streams[x.device]
        assert main!=side
    z=x.new_empty((t,V))
    assert torch_npu.get_npu_format(z)==2
    loss=x.new_empty(())
    s=x.new_empty((t,),dtype=torch.float32)
    row=torch.empty_like(s)
    tmp=x.new_empty((48,),dtype=torch.float32)
    y0,s0,r0,z0=y.data_ptr(),s.data_ptr(),row.data_ptr(),z.data_ptr()
    if upstream is not None:
        assert upstream.shape==() and upstream.dtype==z.dtype and upstream.device==z.device
        g0=upstream.data_ptr()
    for i in range(0,t,tile):
        n=min(t-i,tile)
        assert n>=48
        torch.mm(x[i:i+n],w.T,out=z[i:i+n])
        if overlap:
            side.wait_stream(main)
            ptr=side.npu_stream
        else:ptr=main.npu_stream
        zi,yi,si=z0+2*i*V,y0+8*i,s0+4*i
        op(ptr,48,zi,yi,si,r0+4*i,None,None,n,0)
        if upstream is not None:
            # ce_bwd reads each tile exactly once. Its output can overwrite
            # that tile as soon as the corresponding MTE2 read has completed.
            ce(ptr,48,zi,yi,si,None,g0,zi,n,2)
    if overlap:main.wait_stream(side)
    op(main.npu_stream,48,None,None,None,r0,tmp.data_ptr(),loss.data_ptr(),t,1)
    return loss,s,z

class ProjectCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile):
        loss,s,z=project(x,w,y,tile)
        ctx.save_for_backward(x,w,y,s,z)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        dz=backward(g.contiguous(),z,y,s)
        dx=dz@w
        dw=dz.T@x.view(-1,768)
        return dx.view_as(x),dw,None,None

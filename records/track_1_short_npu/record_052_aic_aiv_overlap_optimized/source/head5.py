"""Token-chunked overlap of the vocabulary projection and training CE.
The main stream owns all large storage. It joins the vector stream before
releasing anything. All offsets are byte addresses for contiguous ND storage.
"""
import torch, torch_npu
from epilogues import symbol, compatible
from ce_ops import ce,backward
op=symbol('pce',6,2)
mat=symbol('head5proj',3,2)
streaming=None
V=50304
def suitable(x,w,y):
    t=y.numel()
    return t in (16384,24576,32768,49152) and x.shape[-1]==768 and x.numel()==768*t and w.shape==(V,768) and (
        compatible(x) and compatible(w) and y.shape==(t,) and y.dtype==torch.int64 and y.device==x.device
        and y.is_contiguous() and w.device==x.device)
_streams={}
def project(x,w,y,tile=1024,mode=0,overlap=True,upstream=None):
    global streaming
    assert suitable(x,w,y)
    t=y.numel()
    x=x.view(t,768)
    if mode==12 and streaming is None:streaming=symbol('head7proj',3,2)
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
        if mode<0:torch.mm(x[i:i+n],w.T,out=z[i:i+n])
        elif mode==12:
            assert n%256==0 and 24%(n//256)==0
            streaming(main.npu_stream,24,x.data_ptr()+i*1536,w.data_ptr(),z0+2*i*V,n,mode)
        else:
            rows=128 if (mode//3)%2==0 else 256
            assert mode<12 and n%rows==0 and 24%(n//rows)==0
            mat(main.npu_stream,24,x.data_ptr()+i*1536,w.data_ptr(),z0+2*i*V,n,mode)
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

class ProjectHead(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile,mode,grad_mode):
        loss,s,z=project(x,w,y,tile,mode)
        ctx.save_for_backward(x,w,y,s,z)
        ctx.grad_mode=grad_mode
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        g=g.contiguous()
        if ctx.grad_mode in (4,5):
            from h37 import run
            # Keep the original K walks. Only the gradient traversal, cache
            # hints and maximum number of queued slabs depend on token count.
            op,weight,pitch,depth={16384:(40,12,1024,0),24576:(43,12,1024,0),32768:(43,12,1024,0),
                                   49152:(44,17,512,2)}[y.numel()]
            if ctx.grad_mode==5 and y.numel()==16384:depth=2
            dx,dw=run(g,z,y,s,x,w,op,weight,pitch,depth=depth)
        elif ctx.grad_mode==3:
            from h13 import run
            dx,dw=run(g,z,y,s,x,w,{16384:10,24576:13,32768:13,49152:44}[y.numel()])
        elif ctx.grad_mode==2:
            from h7 import run
            choice={16384:10,24576:13,32768:14,49152:14}[y.numel()]
            dx,dw=run(g,z,y,s,x,w,choice)
        elif y.numel()==16384:
            from hs import short
            dx,dw=short(g,z,y,s,x,w)
        elif ctx.grad_mode==1 and y.numel()==32768:
            from h6 import run
            dx,dw=run(g,z,y,s,x,w,1024,1024,4,11)
        else:
            from hp import run
            dx,dw=run(g,z,y,s,x,w,1024,2048,0,11)
        return dx,dw,None,None,None,None

"""Preserve the 50304-class loss, only align the derivative storage."""
from phead import project,V
from epilogues import symbol
import torch,torch_npu
import torch.nn.functional as F
op=symbol('pgrad',5,1)
def padded(g,z,y,s):
    assert g.numel()==1 and g.device==z.device and g.dtype==z.dtype==torch.bfloat16
    assert z.shape==(y.numel(),V) and z.is_contiguous() and torch_npu.get_npu_format(z)==2
    assert s.shape==y.shape and s.dtype==torch.float32 and s.is_contiguous() and s.device==z.device
    dz=z.new_empty((z.size(0),V+128))
    assert torch_npu.get_npu_format(dz)==2
    op(torch.npu.current_stream().npu_stream,48,z.data_ptr(),y.data_ptr(),s.data_ptr(),g.data_ptr(),dz.data_ptr(),z.size(0))
    return dz
def grads(dz,x,w,orientation=0):
    w_pad=F.pad(w,(0,0,0,128))
    dx=dz@w_pad
    x2=x.view(-1,768)
    dw=(dz.T@x2)[:V] if orientation==0 else (x2.T@dz).T[:V].contiguous()
    return dx.view_as(x),dw
class PadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile):
        loss,s,z=project(x,w,y,tile)
        ctx.save_for_backward(x,w,y,s,z)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        dx,dw=grads(padded(g.contiguous(),z,y,s),x,w)
        return dx,dw,None,None

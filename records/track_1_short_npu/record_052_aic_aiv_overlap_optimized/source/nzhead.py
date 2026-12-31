"""Align only the smaller right-hand operands, keeping the large derivative in ND."""
import torch,torch_npu
import torch.nn.functional as F
from phead import project,V
from padhead import padded

class LayoutCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile):
        loss,s,z=project(x,w,y,tile)
        ctx.save_for_backward(x,w,y,s,z)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        m=z.size(0)
        dz=padded(g.contiguous(),z,y,s)
        wp=F.pad(w,(0,0,0,128))
        # At T=16384, the NZ right operand for dX changes the accumulation
        # order. Keep the original ND layout at this specific size.
        if m!=16384:wp=torch_npu.npu_format_cast(wp,29)
        # The training view may keep the original three-dimensional base
        # storage, which would create a five-dimensional NZ descriptor.
        # MatmulWeightNz accepts a four-dimensional representation here.
        flat=torch.empty((m,768),dtype=x.dtype,device=x.device)
        flat.copy_(x.view(m,768))
        xn=torch_npu.npu_format_cast(flat,29)
        dx=dz@wp
        dw=(dz.T@xn)[:V]
        return dx.view_as(x),dw,None,None

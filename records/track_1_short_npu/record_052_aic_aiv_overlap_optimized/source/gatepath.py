"""Keep the 12 features saved for gate backward and accumulate into fresh dX."""
from epilogues import symbol,compatible
import torch
import torch.nn.functional as F
op=symbol('gateadd',2,1)
def add_slice(dx,slice_grad):
    t=dx.numel()//768
    assert dx.shape==(1,t,768) and slice_grad.shape==(1,t,12)
    assert compatible(dx) and compatible(slice_grad) and dx.device==slice_grad.device
    op(torch.npu.current_stream().npu_stream,48,slice_grad.data_ptr(),dx.data_ptr(),t)
    return dx
class QKVSlice(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,weight,scale,nz):
        scaled=scale*weight
        if nz and x.shape[1]>=32768:
            import torch_npu
            scaled=torch_npu.npu_format_cast(scaled,29)
        z=F.linear(x,scaled)
        ctx.save_for_backward(x,weight,scaled,scale)
        return z,x[...,:12].contiguous()
    @staticmethod
    def backward(ctx,dz,ds):
        x,w,scaled,scale=ctx.saved_tensors
        dx=torch.matmul(dz,scaled)
        # The previous kernel produced dx on this stream. There is no external
        # alias and no other client of this temporary.
        dw=dz.reshape(-1,2304).T@x.reshape(-1,768)
        ds=ds.contiguous()
        if compatible(dx) and compatible(ds):
            dx=add_slice(dx,ds)
        else:
            dx=dx+F.pad(ds,(0,756))
        return dx,scale*dw,(dw*w).sum().reshape_as(scale),None

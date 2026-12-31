"""NPU gate multiplication and joint input + sigmoid logit gradient."""
import torch, torch_npu
import torch.nn.functional as F
from epilogues import symbol,compatible
op=symbol('av4gate',5,2)
def apply(v,gate,y=None,flags=0,stream=None):
    m=v.numel()//768
    assert v.shape==(1,m,6,128) and gate.shape==(1,m,6)
    assert m%8==0 and compatible(v) and compatible(gate)
    assert y is None or (compatible(y) and y.shape==v.shape and y.device==v.device)
    out=torch.empty_like(v)
    res=torch.empty_like(gate) if y is not None else None
    handle=(torch.npu.current_stream() if stream is None else stream).npu_stream
    op(handle,48,v.data_ptr(),y.data_ptr() if y is not None else None,gate.data_ptr(),
        out.data_ptr(),res.data_ptr() if res is not None else None,m,flags)
    return (out,res) if y is not None else out

class FastGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx,y,x,w,flags):
        gate=torch.sigmoid(F.linear(x,w))
        ctx.save_for_backward(y,x,w,gate)
        ctx.flags=flags
        return apply(y,gate)
    @staticmethod
    def backward(ctx,dy):
        y,x,w,gate=ctx.saved_tensors
        grad_y,dg=apply(dy.contiguous(),gate,y,ctx.flags)
        dw=dg.reshape(-1,6).T@x.reshape(-1,12)
        dx=F.linear(dg,w.T)
        return grad_y,dx,dw,None

def install(ns,state,hits,trace):
    fallback=ns['fused_gated_output']
    def gate_output(y,x,w,nheads):
        if ('avgate' in state['opts'] and torch.is_grad_enabled() and
                nheads==6 and y.ndim==4 and y.shape==(1,y.size(1),6,128) and
                y.size(1) in (16384,24576,32768,49152) and x.shape==(1,y.size(1),12) and
                w.shape==(6,12) and compatible(y) and compatible(x) and
                w.dtype==x.dtype and y.device==x.device==w.device):
            if trace:hits['avgate']+=1
            return FastGate.apply(y,x,w,13)
        return fallback(y,x,w,nheads)
    ns['fused_gated_output']=gate_output

"""One-token smear and its adjoint without full-width slice scaffolding."""
import torch,torch_npu
import torch.nn.functional as F
from epilogues import symbol,compatible,dense_storage
from gatepath import op as gateadd
op=symbol('av4smear',5,1)

class Slice(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        return x,x[1:,:12].contiguous()
    @staticmethod
    def backward(ctx,dx,ds):
        # dx is the unique full-width allocation returned by Smear.backward.
        ds=ds.contiguous()
        assert compatible(dx) and ds.shape==(dx.size(0)-1,12) and dense_storage(ds) and ds.dtype==dx.dtype
        gateadd(torch.npu.current_stream().npu_stream,48,ds.data_ptr(),dx.data_ptr()+1536,dx.size(0)-1)
        return dx

class Smear(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,gate):
        m=x.size(0)
        assert x.shape==(m,768) and compatible(x) and m%8==0
        assert gate.shape==(m-1,1) and gate.is_contiguous() and gate.device==x.device and dense_storage(gate)
        assert gate.dtype==x.dtype
        y=torch.empty_like(x)
        op(torch.npu.current_stream().npu_stream,48,x.data_ptr(),gate.data_ptr(),None,y.data_ptr(),None,m)
        ctx.save_for_backward(x,gate)
        return y
    @staticmethod
    def backward(ctx,grad):
        x,gate=ctx.saved_tensors
        dy=grad.contiguous()
        assert compatible(dy) and dy.shape==x.shape
        dx=torch.empty_like(x)
        p=torch.empty_like(x[:-1])
        assert p.is_contiguous() and dense_storage(p)
        op(torch.npu.current_stream().npu_stream,48,x.data_ptr(),gate.data_ptr(),dy.data_ptr(),dx.data_ptr(),p.data_ptr(),x.size(0))
        return dx,p.sum(-1,keepdim=True)

def smear(x,a,w):
    y,s=Slice.apply(x)
    return Smear.apply(y,a*torch.sigmoid(F.linear(s,w)))

def baseline(x,a,w):
    g=a*torch.sigmoid(F.linear(x[1:,:w.size(-1)],w))
    return torch.cat([x[:1],x[1:]+g*x[:-1]])

def install(ns,state,hits,trace):
    def invoke(x,a,layer):
        if ('avsmear' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and
                x.size(0) in (16384,24576,32768,49152) and x.shape==(x.size(0),768) and compatible(x) and
                layer.weight.shape==(1,12) and layer.weight.dtype==x.dtype==a.dtype):
            if trace:hits['avsmear']+=1
            return smear(x,a,layer.weight)
        g=a*torch.sigmoid(layer(x[1:,:layer.weight.size(-1)]))
        return torch.cat([x[:1],x[1:]+g*x[:-1]])
    ns['r50_smear']=invoke


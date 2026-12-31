"""Exact unit-gamma Q/K RMS + rotary and its adjoint, for the pinned model only."""
import torch
from epilogues import symbol,compatible
op=symbol('qrot',8,2)
def suitable(x,c,s,ve):
    if x.ndim!=3 or x.shape[0]!=1 or x.shape[2]!=2304:return False
    m=x.shape[1]
    return (m in (16384,24576,32768,49152) and c.ndim==2 and c.shape==s.shape and c.shape[0]>=m and c.shape[1]==128
        and not c.requires_grad and not s.requires_grad and all(compatible(t) for t in (x,c,s))
        and (ve is None or (ve.numel()==m*768 and compatible(ve))))
def qf(x,c,s,ve=None):
    assert suitable(x,c,s,ve)
    m=x.size(1)
    q,k,v=[x.new_empty((1,m,6,128)) for _ in range(3)]
    stat=x.new_empty((2,1,m,6,1),dtype=torch.float32)
    op(torch.npu.current_stream().npu_stream,48,*[t.data_ptr() for t in (x,c,s,q,k,v,stat)],
        ve.data_ptr() if ve is not None else None,m,int(ve is not None))
    return q,k,v,stat
def qb(x,c,s,stat,dq,dk,dv):
    m=x.size(1)
    assert all(compatible(t) and t.shape==(1,m,6,128) for t in (dq,dk,dv))
    out=torch.empty_like(x)
    op(torch.npu.current_stream().npu_stream,48,*[t.data_ptr() for t in (x,c,s,dq,dk,dv,stat,out)],m,2)
    return out
class Prep(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,c,s,ve):
        q,k,v,stat=qf(x,c,s,ve)
        ctx.save_for_backward(x,c,s,stat)
        ctx.ve=ve.shape if ve is not None else None
        return q,k,v
    @staticmethod
    def backward(ctx,dq,dk,dv):
        dx=qb(*ctx.saved_tensors,dq.contiguous(),dk.contiguous(),dv.contiguous())
        return dx,None,None,dv.reshape(ctx.ve) if ctx.ve is not None else None

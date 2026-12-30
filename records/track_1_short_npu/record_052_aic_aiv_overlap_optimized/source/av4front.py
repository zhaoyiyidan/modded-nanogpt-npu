"""Record 50 QKV projection, Q/K rotation and shared gate slice.

Drop-in with qrot+gate+qpack. All weights and state_dict entries remain intact.
Only supported short/long training shapes use the tiled kernels.
"""
import torch,torch_npu
from epilogues import compatible
from gatepath import add_slice
from av4pipe import project,restore
from qrot import qb

def supports(x,w,a,c,s,ve):
    m=x.size(1)
    return (x.shape==(1,m,768) and m in (16384,24576,32768,49152) and w.shape==(2304,768) and
            all(compatible(t) for t in (x,w,c,s)) and a.dtype==x.dtype and a.numel()==1 and
            x.device==w.device==a.device==c.device==s.device and c.shape==s.shape and
            c.ndim==2 and c.size(0)>=m and c.size(1)==128 and not c.requires_grad and not s.requires_grad and
            (ve is None or (compatible(ve) and ve.numel()==m*768 and ve.device==x.device)))

class Front(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,a,c,s,ve,tile):
        m=x.size(1)
        weight=a*w
        z,stats,q,k,v=project(x,weight,c,s,ve,tile)
        if m>=32768:weight=torch_npu.npu_format_cast(weight,29)
        ctx.save_for_backward(x,w,weight,a,z,c,s,stats)
        ctx.ve=ve.shape if ve is not None else None
        return q,k,v,x[...,:12].contiguous()

    @staticmethod
    def backward(ctx,dq,dk,dv,ds):
        x,w,weight,a,z,c,s,stats=ctx.saved_tensors
        m=x.size(1)
        dz,dx=restore(z,weight,c,s,stats,dq.contiguous(),dk.contiguous(),dv.contiguous(),False)
        dw=dz.T@x.view(m,768)
        dx=add_slice(dx,ds.contiguous())
        return dx,a*dw,(dw*w).sum().reshape_as(a),None,None,dv.reshape(ctx.ve) if ctx.ve is not None else None,None

def install(ns,state,hits,trace):
    qkv,prep=ns['r50_qkv'],ns['r50_prep']
    def branch(x,w,a,c,s,ve):
        if ('avfront' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and
                supports(x,w,a,c,s,ve)):
            if trace:hits['avfront']+=1
            return Front.apply(x,w,a,c,s,ve,8192)
        z,g=qkv(x,w,a)
        return (*prep(z,c,s,ve),g)
    ns['r50_front']=branch


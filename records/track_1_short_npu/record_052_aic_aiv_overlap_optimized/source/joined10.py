"""Thread the two independent adjoints through a single training-only node."""
import torch,torch_npu
import aq6,rr5
from av4front import supports
from residual import suitable
from joint10 import fused

# Measured shape choices. See the matching per-shape side-by-side trials.
MODES={16384:7,24576:1,32768:1,49152:3}

class PreAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,base,a,b,w,scale,c,s,ve,shift,compact):
        m=x.size(1)
        n,h,inv=rr5.forward(x,base,a,b,3)
        weight=scale*w
        variant=int(m==32768 and ve is not None)+4*int(shift)
        z,stats,q,k,v=aq6.mixed(n,weight,c,s,ve,variant)
        packed=torch_npu.npu_format_cast(weight,29)
        ctx.save_for_backward(x,base,a,b,h,inv,n,w,scale,packed,z,c,s,stats)
        ctx.ve=ve.shape if ve is not None else None
        ctx.shift=shift
        ctx.compact=compact
        ctx.set_materialize_grads(False)
        return q,k,v,n[...,:12].contiguous(),h,base

    @staticmethod
    def backward(ctx,dq,dk,dv,ds,skip,carry):
        x,base,a,b,h,inv,n,w,scale,packed,z,c,s,stats=ctx.saved_tensors
        if skip is None:skip=torch.zeros_like(h)
        if carry is not None:carry=carry.contiguous()
        dz,dn=aq6.restore(z,packed,c,s,stats,dq.contiguous(),dk.contiguous(),dv.contiguous(),ctx.shift)
        if ctx.compact==2 and x.size(1)>=32768:
            from joint38 import fused as run
            mode=8
        elif ctx.compact:
            from joint12 import fused as run
            mode=9 if x.size(1)==16384 else 1
        else:
            run=fused
            mode=MODES[x.size(1)]
        dx,d0,da,db,dw=run(dz,n,h,dn,ds.contiguous(),skip.contiguous(),inv,x,base,a,b,carry,mode)
        return dx,d0,da,db,scale*dw,(dw*w).sum().reshape_as(scale),None,None,dv.reshape(ctx.ve) if ctx.ve is not None else None,None,None

def start(ns,hits,trace,x,base,a,b,layer,attn,args,compact=False):
    if (attn is not None and torch.is_grad_enabled() and x.requires_grad and
        x.shape==(1,x.size(1),768) and x.size(1) in MODES and suitable(x,base,a,b)
        and not ns['_get_rms_gamma'](768,x.dtype,x.device).requires_grad):
        w,out,scale,so=ns['r50_split'](attn.qkvo_w,args.sa_lambdas)
        c,s,ve,shift=args.cos_full,args.neg_sin_full,args.ve,args.key_shift
        if supports(x,w,scale,c,s,ve):
            q,k,v,g,h,z=PreAttention.apply(x,base,a,b,w,scale,c,s,ve,shift,compact)
            if trace:
                if compact==2 and x.size(1)>=32768:hits['joint38_'+str(x.size(1))]+=1
                if compact:hits['sum12']+=1
                else:hits['joined10']+=1
                hits[('sum12_' if compact else 'joined10_')+str(x.size(1))]+=1
                hits['aq6']+=1
                hits['rr5']+=1
                if shift:hits['aq6shift']+=1
            return ((q,k,v,g,out,so),h),z
    return ns['r50_start_res'](x,base,a,b,layer)

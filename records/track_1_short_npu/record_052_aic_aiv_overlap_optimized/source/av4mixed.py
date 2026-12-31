"""Combine fused post-Fixpipe QKV and ordered dX in a single autograd node."""
import torch,torch_npu
from av4front import supports
from av4mat import rotate_grad
from av4proj import mixed
from gatepath import add_slice

class Mixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,a,c,s,ve,wave,stationary=False,layout6=0):
        ctx.wave=wave
        ctx.layout6=layout6
        m=x.size(1)
        weight=a*w
        if layout6:
            from aq6 import mixed as tiled
            mode=int(m==32768 and ve is not None)+4*(layout6==2)
            z,stat,q,k,v=tiled(x,weight,c,s,ve,mode)
        elif stationary:
            from aq5 import mixed as resident
            z,stat,q,k,v=resident(x,weight,c,s,ve,1 if m==32768 and ve is not None else 0,False)
        else:
            z,stat,q,k,v=mixed(x,weight,c,s,ve,1,False)
        weight=torch_npu.npu_format_cast(weight,29)
        tile=4096
        st=stat if layout6 else stat.view(2,3,m//tile,tile,2).permute(2,0,3,1,4).contiguous().view(m//tile,2,tile,6,1)
        ctx.save_for_backward(x,w,weight,a,z,c,s,st)
        ctx.ve=ve.shape if ve is not None else None
        return q,k,v,x[...,:12].contiguous()
    @staticmethod
    def backward(ctx,dq,dk,dv,ds):
        x,w,weight,a,z,c,s,st=ctx.saved_tensors
        m=x.size(1)
        if ctx.layout6:
            from aq6 import restore
            dz,dx=restore(z,weight,c,s,st,dq.contiguous(),dk.contiguous(),dv.contiguous(),ctx.layout6==2)
        else:
            dz,dx=rotate_grad(z,weight,c,s,st,dq.contiguous(),dk.contiguous(),dv.contiguous(),3)
        if ctx.wave:
            from ml4weight import weight_grad
            dw=weight_grad(dz,x)
        else:dw=dz.T@x.view(m,768)
        dx=add_slice(dx,ds.contiguous())
        return (dx,a*dw,(dw*w).sum().reshape_as(a),None,None,dv.reshape(ctx.ve) if ctx.ve is not None else None,None,None,None)[:len(ctx.needs_input_grad)]

def install(ns,state,hits,trace):
    orig=ns['r50_front']
    def branch(x,w,a,c,s,ve):
        if ('avmixed' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and supports(x,w,a,c,s,ve)):
            if trace:hits['avmixed']+=1
            resident='aq5' in state['opts']
            if trace and resident:hits['aq5']+=1
            use_wave='mlwave' in state['opts'] and (x.size(1)>=32768 or 'ml6' in state['opts'])
            return Mixed.apply(x,w,a,c,s,ve,use_wave,resident)
        return orig(x,w,a,c,s,ve)
    ns['r50_front']=branch
    def shifted(x,w,a,c,s,ve,shift):
        if ('aq6' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and supports(x,w,a,c,s,ve)):
            if trace:
                hits['aq6']+=1
                if shift:hits['aq6shift']+=1
            use_wave='mlwave' in state['opts'] and (x.size(1)>=32768 or 'ml6' in state['opts'])
            return Mixed.apply(x,w,a,c,s,ve,use_wave,True,2 if shift else 1)
        q,k,v,g=branch(x,w,a,c,s,ve)
        return q,ns['r50_key'](k) if shift else k,v,g
    ns['r50_shifted_front']=shifted


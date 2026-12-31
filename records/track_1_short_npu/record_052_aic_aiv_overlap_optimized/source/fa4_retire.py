"""Record 50 training attention. Retire completed gradients one tile later."""
import torch,torch_npu
from fa4_tuned import schedule,jobs
from fa4_guard import eligible,Packed
from fa4_early import backward

class Retire(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,scale,window,cuts,prepared,policy):
        ctx.policy=policy
        return Packed.forward(ctx,q,k,v,mask,scale,window,cuts,prepared)
    @staticmethod
    def backward(ctx,dy):
        q,k,v,mx,ss,y,tri,plan=ctx.saved_tensors
        if ctx.policy:
            from fa27 import backward as stream_backward
            dq,dk,dv=stream_backward(q,k,v,dy.contiguous(),mx,ss,y,tri,plan,*ctx.meta,0,0,ctx.policy)
        else:dq,dk,dv=backward(q,k,v,dy.contiguous(),mx,ss,y,tri,plan,*ctx.meta,0)
        return dq,dk,dv,None,None,None,None,None,None

def attention(query,key,value,*,hits=None,pinned=False,policy=0,**cfg):
    if eligible(query,key,value,cfg):
        cuts=cfg['actual_seq_qlen']
        window=cfg['pre_tockens']+1
        mask=cfg['atten_mask']
        prepare=schedule
        if pinned:
            from host5 import schedule as prepare
        plan=prepare(tuple(cuts),window,query.device,torch.npu.current_stream().npu_stream,mask.size(0))
        if plan is not None:
            if hits is not None:hits['fa4early']+=1
            if policy and hits is not None:hits['fa27']+=1
            return (Retire.apply(query,key,value,mask,cfg['scale'],window,cuts,plan,policy),)
    if hits is not None:hits['fa4early_fallback']+=1
    return torch_npu.npu_fusion_attention(query,key,value,**cfg)

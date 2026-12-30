"""Guarded Record 50 TND backward with a fused dot and on-chip Q/K/V reuse."""
from functools import lru_cache
import torch,torch_npu
from fa4_guard import eligible,Packed
from fa4_jobs import jobs
from fa4_dotmix import backward

@lru_cache(maxsize=2)
def triangle(device,stream):
    t=torch.arange(128,device=device)
    return (t[:,None]<t[None,:]).float()*(-1.e25)

@lru_cache(maxsize=2)
def schedule(cuts,window,device,stream,mask_size):
    if not cuts or cuts[-1]>=1024*len(cuts):return None
    lengths=[b-a for a,b in zip((0,*cuts[:-1]),cuts)]
    if min(lengths)<1 or max(lengths)!=mask_size or len(set(lengths))<2:return None
    return torch.from_numpy(jobs(lengths,window)).to(device,non_blocking=True),triangle(device,stream)

class Tuned(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,scale,window,cuts,prepared):
        return Packed.forward(ctx,q,k,v,mask,scale,window,cuts,prepared)
    @staticmethod
    def backward(ctx,dy):
        q,k,v,mx,ss,y,tri,plan=ctx.saved_tensors
        dq,dk,dv=backward(q,k,v,dy.contiguous(),mx,ss,y,tri,plan,*ctx.meta,1)
        return dq,dk,dv,None,None,None,None,None

def attention(query,key,value,*,hits=None,**cfg):
    if eligible(query,key,value,cfg):
        cuts=cfg['actual_seq_qlen']
        window=cfg['pre_tockens']+1
        mask=cfg['atten_mask']
        plan=schedule(tuple(cuts),window,query.device,torch.npu.current_stream().npu_stream,mask.size(0))
        if plan is not None:
            if hits is not None:hits['fa4tuned']+=1
            return (Tuned.apply(query,key,value,mask,cfg['scale'],window,cuts,plan),)
    if hits is not None:hits['fa4tuned_fallback']+=1
    return torch_npu.npu_fusion_attention(query,key,value,**cfg)

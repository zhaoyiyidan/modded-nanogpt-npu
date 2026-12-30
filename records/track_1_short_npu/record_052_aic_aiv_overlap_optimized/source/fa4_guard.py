"""Specialize only the ragged TND FAG path used by Record 50 on CANN 8.5.

For mean document lengths >= 1024, CANN changes the reduction order and
may change the result between repeated calls. Keep those calls native.
The input mask must be the original CausalSelfAttention causal band.
"""
from functools import lru_cache
import torch,torch_npu
from fa4 import native,triangle
from fa4_direct import prepare,_plain
from fa4_pack import backward
from fa4_fast import WINDOWS,FIELDS

@lru_cache(maxsize=2)
def schedule(cuts,window,device,stream,mask_size):
    # A reference implementation change at T / B = 1024 was reproduced
    # on both balanced and extremely ragged sequences (bench_fa4guard).
    if not cuts or cuts[-1]>=1024*len(cuts):return None
    lengths=[b-a for a,b in zip((0,*cuts[:-1]),cuts)]
    if min(lengths)<1 or max(lengths)!=mask_size or len(set(lengths))<2:return None
    return prepare(lengths,window,device)

class Packed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,scale,window,cuts,prepared):
        mode=4 if window in (128,1664) and mask.size(0)==2048 else 0
        y,mx,ss,*_=native(q,k,v,triangle(q.device) if mode==4 else mask,mode,scale,window,cuts)
        plan,tri=prepared
        ctx.save_for_backward(q,k,v,mx,ss,y,tri,plan)
        ctx.meta=scale,window
        return y
    @staticmethod
    def backward(ctx,dy):
        q,k,v,mx,ss,y,tri,plan=ctx.saved_tensors
        dq,dk,dv=backward(q,k,v,dy.contiguous(),mx,ss,y,tri,plan,*ctx.meta)
        return dq,dk,dv,None,None,None,None,None

def eligible(q,k,v,cfg):
    if cfg.keys()!=FIELDS or not torch.is_grad_enabled() or not q.requires_grad:return False
    m=q.size(0)
    if (m,cfg['pre_tockens']+1) not in WINDOWS:return False
    cuts=cfg['actual_seq_qlen']
    mask=cfg['atten_mask']
    return (cfg['head_num']==6 and cfg['input_layout']=='TND' and cfg['sparse_mode']==0
        and cfg['next_tockens']==0 and cuts is cfg['actual_seq_kvlen']
        and isinstance(cuts,(list,tuple)) and m<1024*len(cuts) and cuts[-1]==m
        and mask.ndim==2 and 1024<=mask.size(0)<=2048 and mask.size(0)==mask.size(1)
        and mask.dtype==torch.bool and mask.device==q.device
        and all(z.shape==(m,6,128) and z.dtype==torch.bfloat16 and z.device==q.device
                and _plain(z) and z.data_ptr()%32==0 for z in (q,k,v))
        and q.device.index==torch.npu.current_device())

def attention(query,key,value,*,hits=None,**cfg):
    if eligible(query,key,value,cfg):
        cuts=cfg['actual_seq_qlen']
        window=cfg['pre_tockens']+1
        mask=cfg['atten_mask']
        plan=schedule(tuple(cuts),window,query.device,torch.npu.current_stream().npu_stream,mask.size(0))
        if plan is not None:
            if hits is not None:hits['fa4pack']+=1
            return (Packed.apply(query,key,value,mask,cfg['scale'],window,cuts,plan),)
    if hits is not None:hits['fa4pack_fallback']+=1
    return torch_npu.npu_fusion_attention(query,key,value,**cfg)

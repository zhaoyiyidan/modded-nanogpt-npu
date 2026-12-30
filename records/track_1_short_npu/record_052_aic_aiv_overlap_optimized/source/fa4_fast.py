"""Record 50 training only. Retain CANN's forward and consume its saved
softmax statistics from the native 8-float-per-row format in the adjoint.
The input mask must be the unmodified one built by CausalSelfAttention.
"""
from functools import lru_cache
import torch,torch_npu
from fa4 import native,triangle
from fa4_direct import prepare,backward,_plain

WINDOWS={(16384,128),(16384,384),(16384,896),(32768,384),(32768,896),
         (24576,128),(24576,384),(24576,640),(24576,768),(24576,896),(24576,1408),(24576,1664),
         (49152,640),(49152,1408),(49152,768),(49152,1664)}
FIELDS={'pre_tockens','next_tockens','actual_seq_qlen','actual_seq_kvlen',
        'sparse_mode','scale','input_layout','head_num','atten_mask'}

@lru_cache(maxsize=2)
def schedule(cuts,window,device,stream):
    # Train uses the same pair of windows in all ten attention layers.
    # Key by value, including stream, to avoid reusing changed BOS lists.
    lengths=[b-a for a,b in zip((0,*cuts[:-1]),cuts)]
    if min(lengths)<1 or max(lengths)!=2048 or len(set(lengths))<2:return None
    return prepare(lengths,window,device)

def eligible(q,k,v,cfg):
    if cfg.keys()!=FIELDS or not torch.is_grad_enabled() or not q.requires_grad:return False
    m=q.size(0)
    if (m,cfg['pre_tockens']+1) not in WINDOWS:return False
    cuts=cfg['actual_seq_qlen']
    mask=cfg['atten_mask']
    return (cfg['head_num']==6 and cfg['input_layout']=='TND' and cfg['sparse_mode']==0
            and cfg['next_tockens']==0 and cuts is cfg['actual_seq_kvlen']
            and isinstance(cuts,(list,tuple)) and cuts and cuts[-1]==m
            and mask.shape==(2048,2048) and mask.dtype==torch.bool and mask.device==q.device
            and all(z.shape==(m,6,128) and z.dtype==torch.bfloat16 and z.device==q.device
                    and _plain(z) and z.data_ptr()%32==0 for z in (q,k,v))
            and q.device.index==torch.npu.current_device())

class Fast(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,mask,scale,window,cuts,prepared):
        mode=4 if window in (128,1664) else 0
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

def attention(query,key,value,*,hits=None,**cfg):
    if eligible(query,key,value,cfg):
        cuts=cfg['actual_seq_qlen']
        window=cfg['pre_tockens']+1
        prepared=schedule(tuple(cuts),window,query.device,torch.npu.current_stream().npu_stream)
        if prepared is not None:
            if hits is not None:hits['fa4fast']+=1
            return (Fast.apply(query,key,value,cfg['atten_mask'],cfg['scale'],window,cuts,prepared),)
    if hits is not None:hits['fa4fast_fallback']+=1
    return torch_npu.npu_fusion_attention(query,key,value,**cfg)

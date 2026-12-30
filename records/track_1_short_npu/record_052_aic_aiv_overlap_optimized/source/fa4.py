"""Select equivalent native TND masks independently for training fwd and bwd.
One unmodified attention per call. Reuse ordinary PyTorch autograd when both
directions select the same mask mode. Causal band is only for equal Q/K lengths.
"""
import torch,torch_npu

def native(q,k,v,mask,mode,scale,window,cuts):
    return torch_npu.npu_fusion_attention(q,k,v,q.size(1),'TND',atten_mask=mask,
        scale=scale,sparse_mode=mode,pre_tockens=window-1,next_tockens=0,
        actual_seq_qlen=cuts,actual_seq_kvlen=cuts)

def grad(q,k,v,dy,mask,mode,scale,window,cuts,smax,ssum,y,seed,offset,numels):
    return torch.ops.npu.npu_fusion_attention_grad(q,k,v,dy,q.size(1),'TND',
        atten_mask=mask,softmax_max=smax,softmax_sum=ssum,attention_in=y,scale_value=scale,
        sparse_mode=mode,pre_tockens=window-1,next_tockens=0,
        actual_seq_qlen=cuts,actual_seq_kvlen=cuts,seed=seed,offset=offset,numels=numels)[:3]

class SplitMode(torch.autograd.Function):
    @staticmethod
    def forward(ctx,q,k,v,fmask,bmask,fmode,bmode,scale,window,cuts):
        y,smax,ssum,_,seed,offset,numels=native(q,k,v,fmask,fmode,scale,window,cuts)
        ctx.save_for_backward(q,k,v,bmask,smax,ssum,y)
        ctx.meta=bmode,scale,window,cuts,seed,offset,numels
        return y
    @staticmethod
    def backward(ctx,dy):
        q,k,v,mask,smax,ssum,y=ctx.saved_tensors
        mode,scale,window,cuts,seed,offset,numels=ctx.meta
        d=grad(q,k,v,dy.contiguous(),mask,mode,scale,window,cuts,smax,ssum,y,seed,offset,numels)
        return *d,None,None,None,None,None,None,None

_tri_cache={}
def triangle(device):
    if device not in _tri_cache:
        _tri_cache[device]=torch.ones(2048,2048,dtype=torch.bool,device=device).triu_(1)
    return _tri_cache[device]
def run(q,k,v,mask,scale,window,cuts,fmode,bmode):
    assert fmode in (0,1,4) and bmode in (0,1,4) and mask.size(-1)<=2048
    a=triangle(q.device) if fmode==4 else mask
    b=triangle(q.device) if bmode==4 else mask
    if fmode==bmode:
        return native(q,k,v,a,fmode,scale,window,cuts)[0]
    return SplitMode.apply(q,k,v,a,b,fmode,bmode,scale,window,cuts)

# Each retained direction beat mode 0 on all four FineWeb boundary sets
# (two ranks, two microbatches) and matched the signed BF16 bit patterns.
# No approximation or change in the logical window applies.
routes={(16384,128):(4,0),(24576,1408):(0,4),(32768,896):(0,4),(49152,640):(0,4),
        (49152,768):(0,4),(49152,1408):(0,4),(49152,1664):(4,4)}

def attention(active,query,key,value,**cfg):
    window=cfg['pre_tockens']+1
    route=routes.get((query.size(0),window)) if active and torch.is_grad_enabled() else None
    if (not route or cfg['head_num']!=6 or cfg['input_layout']!='TND' or
        query.dtype!=torch.bfloat16 or cfg['actual_seq_qlen'] is not cfg['actual_seq_kvlen']
        or cfg['atten_mask'].size(-1)>2048 or cfg['sparse_mode']!=0 or cfg['next_tockens']!=0):
        return torch_npu.npu_fusion_attention(query,key,value,**cfg)
    # The caller in the fixed source uses only item 0 of the API result.
    y=run(query,key,value,cfg['atten_mask'],cfg['scale'],window,cfg['actual_seq_qlen'],*route)
    return (y,)

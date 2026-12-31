"""One dense gradient for four *distinct* tables with the same input ids.

Every table is looked up once, then the caller reuses the two value
activations at the original layers. Their BF16 incoming gradients have
already been accumulated by autograd when this backward starts. Only the
feature axis is concatenated. No tokens, tables or optimizer state are
merged across microbatches, and all four AccumulateGrad hooks stay live.
"""
import torch
import torch.nn.functional as F
V=50304
D=768

class Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx,ids,v2,v1,v0,tok):
        ctx.save_for_backward(ids)
        return tuple(F.embedding(ids,t) for t in (tok,v0,v1,v2))
    @staticmethod
    def backward(ctx,dt,g0,g1,g2):
        ids,=ctx.saved_tensors
        packed=torch.cat((dt,g0,g1,g2),dim=1)
        grad=torch.ops.aten.embedding_dense_backward.default(packed,ids,V,-1,False)
        tok,v0,v1,v2=(part.contiguous() for part in grad.split(D,dim=1))
        return None,v2,v1,v0,tok

def install(ns,state,hits,trace):
    def apply(ids,token,values):
        if ('avembed' in state['opts'] and torch.is_grad_enabled() and len(values)==3 and
                ids.ndim==1 and ids.numel() in (16384,32768,49152) and ids.dtype==torch.int32 and
                ids.is_contiguous() and ids.device.type=='npu' and
                ('avlarge' not in state['opts'] or ids.numel()>=32768) and
                all(t.weight.shape==(V,D) and t.weight.dtype==torch.bfloat16 and t.weight.device==ids.device and
                    t.weight.requires_grad and t.padding_idx is None and t.max_norm is None and
                    not t.scale_grad_by_freq and not t.sparse for t in (token,*values))):
            if trace:hits['avembed']+=1
            x,*ve=Lookup.apply(ids,values[2].weight,values[1].weight,values[0].weight,token.weight)
            return x,ve
        return token(ids),[value(ids) for value in values]
    ns['r50_embed']=apply


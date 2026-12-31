"""Four distinct [50304,768] table gradients with common ids and no cat/split."""
import functools
import torch
import torch.nn.functional as F
from av4embed import D,V
from epilogues import symbol,compatible,dense_storage

@functools.lru_cache(None)
def _op():return symbol('av4embrow',12,4)

# Characterize only alternate CANN partition arrangements. A configuration
# enters the training path only after av4embrow_bench validates it.
def partition(m,mode):
    if m==49152:return 48,1024,1024
    assert m==32768
    return ((32,683,682),(16,682,683),(47,683,667),
            (16,688,680),(32,680,688),(47,688,432))[mode]

def sort_ids(ids,order):
    x=ids.float()
    if order&2:x=x.neg()
    keys,pos=torch.sort(x,descending=bool(order&1))
    if order&2:keys=keys.neg()
    if order&4:
        keys=keys.flip((0,))
        pos=pos.flip((0,))
    return keys.int().contiguous(),pos.int().contiguous()

def grads(ids,upstream,order=0,mode=0,tile=4,shared=False):
    assert ids.ndim==1 and ids.dtype==torch.int32 and ids.numel() in (32768,49152)
    m=ids.numel()
    c,n,r=partition(m,mode)
    assert c*n+(48-c)*r==m and max(n,r)<=1024 and tile in (2,4)
    src=[g.contiguous() for g in upstream]
    assert len(src)==4 and all(g.device==ids.device and g.shape==(m,D) and compatible(g) for g in src)
    key,pos=sort_ids(ids,order)
    # Direct writes touch only nonempty rows. Zero the entire gradient first.
    if shared:target=tuple(src[0].new_zeros((4,V,D)).unbind(0))
    else:target=tuple(g.new_zeros((V,D)) for g in src)
    parts=torch.empty((96,4*D),device=ids.device,dtype=torch.float32)
    edges=torch.empty((48,8),device=ids.device,dtype=torch.int32)
    assert all(t.is_contiguous() and dense_storage(t) and t.data_ptr()%32==0
               for t in (key,pos,*target,parts,edges))
    _op()(torch.npu.current_stream().npu_stream,48,key.data_ptr(),pos.data_ptr(),
          *(t.data_ptr() for t in (*src,*target,parts,edges)),c,n,r,tile)
    return target

class Lookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx,ids,v2,v1,v0,tok,config):
        ctx.save_for_backward(ids)
        ctx.config=config
        return tuple(F.embedding(ids,t) for t in (tok,v0,v1,v2))
    @staticmethod
    def backward(ctx,*upstream):
        ids,=ctx.saved_tensors
        upstream=tuple(g.contiguous() for g in upstream)
        if all(g.shape==(ids.numel(),D) and compatible(g) for g in upstream):
            tok,v0,v1,v2=grads(ids,upstream,*ctx.config)
        else:
            tok,v0,v1,v2=(torch.ops.aten.embedding_dense_backward.default(g,ids,V,-1,False) for g in upstream)
        return None,v2,v1,v0,tok,None

def install(ns,state,hits,trace):
    orig=ns['r50_embed']
    def apply(ids,token,values):
        opts=state['opts']
        if ('avrows' in opts and torch.is_grad_enabled() and len(values)==3 and
            ids.ndim==1 and ids.numel() in (32768,49152) and ids.dtype==torch.int32 and
            ids.is_contiguous() and ids.device.type=='npu' and
            ('rowlong' not in opts or ids.numel()==49152) and
            all(t.weight.shape==(V,D) and t.weight.dtype==torch.bfloat16 and t.weight.device==ids.device and
                t.weight.requires_grad and t.padding_idx is None and t.max_norm is None and
                not t.scale_grad_by_freq and not t.sparse for t in (token,*values))):
            if trace:hits['avrows']+=1
            order=next((i for i in range(1,8) if 'roword'+str(i) in opts),0)
            mode=next((i for i in range(1,6) if 'rowpart'+str(i) in opts),0)
            config=(order,mode,2 if 'rowtwo' in opts else 4,'rowshare' in opts)
            x,*ve=Lookup.apply(ids,values[2].weight,values[1].weight,values[0].weight,token.weight,config)
            return x,ve
        return orig(ids,token,values)
    ns['r50_embed']=apply

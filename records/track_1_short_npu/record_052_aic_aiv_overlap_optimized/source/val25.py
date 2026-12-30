"""Full-length evaluation specialization of the tested training projectors.

No chunk boundary is introduced before the validation head or attention.
Only forward kernels are needed and only for a full 262144-token local block.
"""
import torch, torch_npu
from epilogues import compatible
from rr5 import _op as rr
from ar20 import project as ar
from aq6 import op as aq
from ml4l1 import _l1 as up
from ml4reduce import op as down
M=262144

def stream():return torch.npu.current_stream().npu_stream
def valid(x,*args):
    assert not torch.is_grad_enabled()
    assert x.shape==(1,M,768) and all(compatible(z) and z.device==x.device for z in (x,*args))

def pre(x,z,a,b,mode=3):
    valid(x,z)
    assert x.shape==z.shape and a.dtype==b.dtype==x.dtype and x.device==a.device==b.device
    assert a.numel()==b.numel()==1 and mode in range(4)
    n,h=torch.empty_like(x),torch.empty_like(x)
    inv=x.new_empty((1,M,1),dtype=torch.float32)
    rr(stream(),48,*[t.data_ptr() for t in (x,z,a,b,h,n,inv)],M,mode)
    return n,h,inv

def front(x,w,c,s,ve,shift,policy=0):
    valid(x,w,c,s)
    assert w.shape==(2304,768) and c.shape==s.shape and c.shape[0]>=M and c.size(1)==128
    assert ve is None or (compatible(ve) and ve.numel()==M*768 and ve.device==x.device)
    assert policy in range(4)
    z=x.new_empty((M,2304))
    stat=x.new_empty((M//8,2,3,8,2),dtype=torch.float32)
    q,k,v=[x.new_empty((1,M,6,128)) for _ in range(3)]
    aq(stream(),24,x.data_ptr(),w.data_ptr(),z.data_ptr(),c.data_ptr(),s.data_ptr(),
        None if ve is None else ve.data_ptr(),q.data_ptr(),k.data_ptr(),v.data_ptr(),
        stat.data_ptr(),M,policy+4*int(shift))
    return q,k,v

def post(u,w,x,policy=3):
    valid(x,u,w)
    assert u.shape==x.shape and w.shape==(768,768) and policy in range(8)
    tmp,n,h=[torch.empty_like(x) for _ in range(3)]
    inv=x.new_empty((1,M,1),dtype=torch.float32)
    ar(stream(),24,*[t.data_ptr() for t in (u,w,x,tmp,h,n,inv)],M,policy)
    return n,inv,h

def activate(x,w,mode=0):
    valid(x,w)
    assert w.shape==(3072,768) and mode in (0,1)
    r=x.new_empty((1,M,3072))
    p=torch.empty_like(r)
    up(stream(),24,x.data_ptr(),w.data_ptr(),r.data_ptr(),p.data_ptr(),M,0,mode)
    return p

def combine(p,wn,h):
    valid(h,p)
    assert p.shape==(1,M,3072) and wn.shape==(3072,768)
    assert wn.device==h.device and wn.dtype==h.dtype and torch_npu.get_npu_format(wn)==29
    out=torch.empty_like(h)
    down(stream(),24,p.data_ptr(),wn.data_ptr(),h.data_ptr(),out.data_ptr(),M,3072,8,5)
    return out
# Only validation uses this path. During a body comparison run the same
# forward once with the specialization disabled, then compare all final
# BF16 hidden activations immediately before the shared validation head.
_use=True
_counts={}
def record(key):
    _counts[key]=_counts.get(key,0)+1
def install(ns,state):
    start,shifted,project,join,mlp=[ns['r50_'+q] for q in ('start_res','shifted_front','project20','norm_mlp','mlp')]
    attention=ns['r50_attn']
    def band35(width):
        return (_use and 'val25' in state['opts'] and not torch.is_grad_enabled()
                and width in (128,384,640,768,896,1408,1664,2560))
    def attend(q,k,v,**kw):
        if kw['atten_mask'] is not None:return attention(q,k,v,**kw)
        from fa4 import triangle
        assert band35(kw['pre_tockens']+1) and kw['sparse_mode']==kw['next_tockens']==0
        assert kw['actual_seq_qlen'] is kw['actual_seq_kvlen'] and kw['actual_seq_qlen'][-1]==M
        assert q.shape==k.shape==v.shape==(M,6,128) and q.dtype==torch.bfloat16
        assert kw['input_layout']=='TND' and kw['head_num']==6
        record('band')
        kw.update(atten_mask=triangle(q.device),sparse_mode=4)
        return torch_npu.npu_fusion_attention(q,k,v,**kw)
    ns.update(r50_band35=band35,r50_attn=attend)
    def active(x):
        return (_use and 'val25' in state['opts'] and not torch.is_grad_enabled()
                and x.shape==(1,M,768) and compatible(x))
    def begin(x,z,a,b,layer):
        if layer!=6 and active(x):
            record('residual')
            n,h,_=pre(x,z,a,b,3)
            return (n,h),z
        return start(x,z,a,b,layer)
    def front25(x,w,a,c,s,ve,shift):
        if active(x):
            record('qkv')
            u=front(x,a*w,c,s,ve,shift,1)
            return (*u,x[...,:12].contiguous())
        return shifted(x,w,a,c,s,ve,shift)
    def proj(y,w,a):
        if active(y):
            record('project')
            return y,w,a,3
        return project(y,w,a)
    def block(h,x,f):
        if active(x):
            record('mlp')
            p=activate(x,f.c_fc,0)
            wn=torch_npu.npu_format_cast(f.c_proj.clone(),29)
            return combine(p,wn,h)
        return mlp(h,x,f)
    def norm25(x,t,gamma,f):
        if isinstance(t,tuple) and active(x):
            u,w,a,policy=t
            n,_,h=post(u,a*w,x,policy)
            return block(h,n,f)
        return join(x,t,gamma,f)
    ns.update(r50_start_res=begin,r50_shifted_front=front25,r50_project20=proj,r50_norm_mlp=norm25,r50_mlp=block)

def body_pair(fn):
    import json,torch.distributed as dist
    global _use
    assert not torch.is_grad_enabled()
    _counts.clear()
    try:
        _use=False
        base=fn()
    finally:
        _use=True
    assert not _counts
    candidate=fn()
    assert base.shape==candidate.shape==(1,M,768)
    assert base.dtype==candidate.dtype==torch.bfloat16
    bad=int((base.view(torch.int16)!=candidate.view(torch.int16)).int().sum())
    rank=dist.get_rank()
    with open(f'bodypair_{rank}.jsonl','a') as f:
        f.write(json.dumps(dict(rank=rank,counts=_counts,elements=base.numel(),bad=bad))+'\n')
    assert bad==0,(_counts,bad)
    return candidate

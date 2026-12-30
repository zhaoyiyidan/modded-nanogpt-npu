"""Per-Cube reusable FP32 gradient scratch and fused BF16 conversion."""
from fa4_direct import pre,bits,symbol,_plain
import torch
_pack=symbol('fa4pack',12,4)
def inner(q,k,v,dy,mx,ss,dt,mask,plan,scale,w):
    m=q.size(0)
    work=q.new_empty((24,2,3,128,128),dtype=torch.float32)
    g=q.new_empty((24,3,2048,128),dtype=torch.float32)
    out=q.new_empty((3,m,6,128))
    _pack(torch.npu.current_stream().npu_stream,24,
        *[z.data_ptr() for z in (q,k,v,dy,work,g,mx,ss,dt,mask,plan,out)],m,plan.size(1),w,bits(scale))
    return tuple(out.unbind(0))
def backward(q,k,v,dy,mx,ss,y,mask,plan,scale,w):
    m=q.size(0)
    assert m%32==0 and 0<m<=49152
    assert all(z.shape==(m,6,128) and z.dtype==torch.bfloat16 for z in (q,k,v,dy,y))
    assert mx.shape==ss.shape==(m,6,8) and mx.dtype==ss.dtype==mask.dtype==torch.float32
    assert plan.shape[0]==24 and plan.shape[-1]==4 and plan.dtype==torch.int32
    assert mask.shape==(128,128) and all(_plain(z) and z.device==q.device for z in (q,k,v,dy,y,mx,ss,mask,plan))
    return inner(q,k,v,dy,mx,ss,pre(y,dy),mask,plan,scale,w)

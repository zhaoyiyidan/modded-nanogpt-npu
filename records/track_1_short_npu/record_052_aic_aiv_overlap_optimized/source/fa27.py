"""Retire dQ, dK and dV when their last contribution reaches the accumulator."""
from fa4_direct import bits,symbol,_plain
import torch
_spacing=symbol('fa27',12,7)
def backward(q,k,v,dy,mx,ss,y,mask,plan,scale,w,gap,space,policy):
    m=q.size(0)
    assert m in (16384,24576,32768,49152) and 0<=policy<128 and gap%16==space%16==0 and 0<=gap<=32768 and 0<=space<=32768
    assert all(z.shape==(m,6,128) and z.dtype==torch.bfloat16 for z in (q,k,v,dy,y))
    assert mx.shape==ss.shape==(m,6,8) and mx.dtype==ss.dtype==mask.dtype==torch.float32
    assert plan.shape[0]==24 and plan.shape[-1]==4 and plan.dtype==torch.int32
    assert mask.shape==(128,128) and all(_plain(z) and z.device==q.device for z in (q,k,v,dy,y,mx,ss,mask,plan))
    work=q.new_empty((24,6*128*128+gap),dtype=torch.float32)
    g=q.new_empty((24,3*2048*128+space),dtype=torch.float32)
    out=q.new_empty((3,m,6,128))
    _spacing(torch.npu.current_stream().npu_stream,24,
        *[z.data_ptr() for z in (q,k,v,dy,work,g,mx,ss,y,mask,plan,out)],m,plan.size(1),w,bits(scale),gap,space,policy)
    return tuple(out.unbind(0))

from epilogues import symbol,compatible
import torch
fn=symbol('kshift',2,2)
def shift(x,mode):
    assert x.ndim==4 and x.shape[0]==1 and x.shape[1]>=2 and x.shape[2:]==(6,128)
    assert compatible(x) and mode in range(8)
    y=torch.empty_like(x)
    fn(torch.npu.current_stream().npu_stream,48,x.data_ptr(),y.data_ptr(),x.size(1),mode)
    return y
class Key(torch.autograd.Function):
    @staticmethod
    def forward(ctx,k,mode):
        ctx.mode=mode
        return shift(k,mode)
    @staticmethod
    def backward(ctx,g):
        return shift(g.contiguous(),ctx.mode+1),None
def baseline(k):
    k[:,1:,:,32:64]=k[:,:-1,:,32:64]
    k[:,1:,:,96:]=k[:,:-1,:,96:]
    return k
def apply_key(k,use=True,variant=0):
    if use and k.shape[0]==1 and k.shape[1]>=2 and k.shape[2:]==(6,128) and compatible(k):
        return Key.apply(k,variant)
    return baseline(k)

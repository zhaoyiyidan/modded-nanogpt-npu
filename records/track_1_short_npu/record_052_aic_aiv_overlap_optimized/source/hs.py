"""16384 rows have a native 384-wide K split. Preserve it with two half batches."""
import torch
import torch.nn.functional as F
from overlap import dex
from h4 import nz
from padhead import V
from phead import project
def short(g,z,y,s,x,w):
    assert x.numel()==16384*768 and z.shape==(16384,V)
    wp=F.pad(w,(0,0,0,128))
    d,dx=dex(g,z,y,s,wp,8192)
    small=x.new_empty((16384,768))
    small.copy_(x.view(16384,768))
    dw=(d.T@nz(small))[:V]
    return dx.view_as(x),dw

class Short(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,y,tile):
        loss,s,z=project(x,w,y,tile)
        ctx.save_for_backward(x,w,y,s,z)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,w,y,s,z=ctx.saved_tensors
        return (*short(g.contiguous(),z,y,s,x,w),None,None)

"""Fused residual weighting and unit RMS for the exact Record 50 training layout."""
import torch
from residual import suitable
from epilogues import symbol
_op=symbol('rr5',7,2)
def forward(x,z,a,b,mode):
    m=x.size(1)
    assert suitable(x,z,a,b) and x.shape==(1,m,768) and m in (16384,24576,32768,49152)
    assert z.device==x.device and mode in range(4)
    h,y=torch.empty_like(x),torch.empty_like(x)
    inv=x.new_empty((1,m,1),dtype=torch.float32)
    _op(torch.npu.current_stream().npu_stream,48,*[t.data_ptr() for t in (x,z,a,b,h,y,inv)],m,mode)
    return y,h,inv

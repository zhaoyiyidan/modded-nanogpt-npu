"""Stationary L1 projection. Keep a 768x256 weight slice on each Cube."""
import torch
from epilogues import symbol,compatible
_l1=symbol('ml4l1',4,3)
_stream=None
_active=False

def use_streaming(enabled):
    global _stream,_active
    if enabled and _stream is None:_stream=symbol('ml9up',4,3)
    _active=enabled

def stationary(x,w,r=None):
    m=x.numel()//768
    assert x.size(-1)==768 and m in (16384,24576,32768,49152)
    assert compatible(x) and compatible(w) and w.shape==(3072,768)
    y=x.new_empty((*x.shape[:-1],3072))
    back=r is not None
    if back:
        assert r.shape==y.shape and compatible(r)
    else:
        r=torch.empty_like(y)
    kernel,mode=_l1,4 if back else 0
    if _active and (back or m==16384):
        kernel,mode=_stream,7 if back else 1
    kernel(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),
        r.data_ptr(),y.data_ptr(),m,0,mode)
    return y if back else (y,r)

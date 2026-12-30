"""Record 50 CANN MatMulV2 K order with optional residual in the AIV epilogue."""
import torch,torch_npu
from epilogues import symbol,compatible
op=symbol('ml4down',4,4)

def reduce_rows(x,w,h=None):
    k=x.size(-1)
    m=x.numel()//k
    assert x.ndim in (2,3) and k in (2304,3072) and w.shape==(k,768)
    assert compatible(x) and w.device==x.device and w.dtype==x.dtype
    nz=torch_npu.get_npu_format(w)==29
    assert nz or compatible(w)
    if m not in (16384,24576,32768,49152):
        return x@w if h is None else h+(x@w)
    y=x.new_empty((*x.shape[:-1],768))
    if h is not None:assert h.shape==y.shape and compatible(h) and h.device==x.device
    mode=int(nz)+(4 if h is not None else 0)
    op(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),None if h is None else h.data_ptr(),
        y.data_ptr(),m,k,8,mode)
    return y

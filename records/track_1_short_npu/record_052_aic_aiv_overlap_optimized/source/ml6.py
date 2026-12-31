import torch,torch_npu
from epilogues import compatible,symbol
_op=symbol('ml6',3,2)
def variants(m):
    if m==3072:return tuple(range(14))+(16,17)
    if m==2304:return (0,1,2,3)+tuple(range(6,14))+(16,17)
    if m==768:return tuple(range(10,18))
    raise ValueError(m)
def short_dw(a,b,mode):
    m=a.size(-1)
    assert mode in variants(m) and a.numel()==16384*m and b.numel()==16384*768
    assert b.size(-1)==768 and a.device==b.device and compatible(a) and compatible(b)
    if mode%2:b=torch_npu.npu_format_cast(b.view(16384,768),29)
    y=a.new_empty((m,768))
    _op(torch.npu.current_stream().npu_stream,24,a.data_ptr(),b.data_ptr(),y.data_ptr(),m,mode)
    return y

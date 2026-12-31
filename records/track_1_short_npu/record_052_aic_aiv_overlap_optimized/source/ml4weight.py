"""Record 50 CANN 8.5.0 (910_9382) BF16 dW with ordered 384-token groups.

The output is [left_width, 768] with a flat token dimension on the inputs.
The 16K case has a different MatMulV2 schedule and stays on the native path.
"""
import torch
from epilogues import compatible, symbol

_wave=symbol('ml4wave',4,3)
_slab=None
_active=False
_short=False
_cached=False
_op8=None
_op34=None
_strips=False
_strip_hits=None
_POLICY={(k,m):(3,0) for k in (24576,32768,49152) for m in (768,2304,3072)}
def select_strips(enabled,hits):
    global _strips,_op34,_strip_hits
    _strips=enabled
    _strip_hits=hits
    if enabled and _op34 is None:_op34=symbol('ml34',4,4)
def use_slab(enabled,short=False,cached=False):
    global _slab,_active,_short,_cached,_op8
    _active=enabled
    _short=short
    _cached=cached
    if cached and _op8 is None:_op8=symbol('ml8',4,3)
    if enabled and _slab is None:_slab=symbol('ml5slab',4,3)

def weight_grad(a,b):
    m=a.size(-1)
    k=a.numel()//m
    assert b.size(-1)==768 and b.numel()==k*768
    if _short and k==16384 and m in (3072,2304,768) and a.device==b.device and (
            compatible(a) and compatible(b) and not torch.is_grad_enabled()):
        from ml6 import short_dw
        return short_dw(a,b,{3072:4,2304:9,768:14}[m])
    if (k not in (49152,32768) or m not in (3072,2304,768) or a.device!=b.device
            or not compatible(a) or not compatible(b) or torch.is_grad_enabled()):
        return a.reshape(k,m).T@b.reshape(k,768)
    if _strips and (k,m) in _POLICY:
        if _strip_hits is not None:_strip_hits['ml34_'+str(k)+'_'+str(m)]+=1
        mode,gap=_POLICY[k,m]
        assert mode in range(9) and gap>=0 and gap%16==0
        scratch=a.new_empty((25,m*768+gap),dtype=torch.float32)
        out=a.new_empty((m,768))
        _op34(torch.npu.current_stream().npu_stream,24,a.data_ptr(),b.data_ptr(),
              scratch.data_ptr(),out.data_ptr(),m,k,gap,mode)
        return out
    scratch=a.new_empty((25,m,768),dtype=torch.float32)
    out=a.new_empty((m,768))
    op=_slab if _active else _wave
    choice=(12 if k==32768 and m!=768 else 13) if _active else 1
    if _cached and (k==49152 or m==2304):
        op,choice=_op8,0
    op(torch.npu.current_stream().npu_stream,24,a.data_ptr(),b.data_ptr(),
       scratch.data_ptr(),out.data_ptr(),m,k,choice)
    return out

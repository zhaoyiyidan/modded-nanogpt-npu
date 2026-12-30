"""Selective 32768-token MLP dW wrapper around the validated ml49 kernel.

The ml49 mode-7 schedule is bitwise identical to torch.matmul on BF16 inputs
and was measured faster than ml46/ml40 for the 32768-token panel.  This
wrapper intentionally leaves all other shapes on the existing ml40 path.
"""
import torch
from epilogues import symbol, compatible
from ml40 import address

_op = symbol('ml49', 4, 3)

def dw(p, g, mode=7):
    m = g.size(1)
    assert m == 32768
    assert g.shape == (1, m, 768)
    pitch = address(m, p)
    assert compatible(g) and g.device == p.device
    tmp = g.new_empty((5, 24, 128, 256), dtype=torch.float32)
    out = g.new_empty((3072, 768))
    _op(torch.npu.current_stream().npu_stream, 24,
        p.data_ptr(), g.data_ptr(), tmp.data_ptr(), out.data_ptr(), m, pitch, mode)
    return out

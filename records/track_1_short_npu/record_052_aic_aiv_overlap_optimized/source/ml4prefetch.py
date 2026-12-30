"""Production ND-only CATLASS MLP projection, matched to bench_ml4up modes 2/3.

The preloader fetches the next CTA's first K tile into a free L1 slot.
This preserves the original K order and all BF16 rounding boundaries.
"""
import torch
from epilogues import symbol,compatible,mix
op=symbol('ml4up',5,2)
def project(x,fc):
    m=x.numel()//768
    if m not in (16384,24576,32768,49152):
        return mix(x,fc)
    assert x.size(-1)==768 and fc.shape==(3072,768) and compatible(x) and compatible(fc)
    r=x.new_empty((*x.shape[:-1],3072))
    p=torch.empty_like(r)
    mode=2 if m==16384 else 3
    op(torch.npu.current_stream().npu_stream,24,x.data_ptr(),fc.data_ptr(),r.data_ptr(),p.data_ptr(),None,m,mode)
    return p,r

def short_adjoint(g,cp,r):
    assert g.shape[-1]==768 and g.numel()==16384*768 and cp.shape==(3072,768)
    assert r.shape==(*g.shape[:-1],3072) and all(map(compatible,(g,cp,r)))
    dr=torch.empty_like(r)
    op(torch.npu.current_stream().npu_stream,24,g.data_ptr(),cp.data_ptr(),r.data_ptr(),dr.data_ptr(),None,16384,10)
    return dr


"""Record 50 head. Only the 3 calibrated local token counts are eligible."""
import torch, torch_npu
from epilogues import symbol
gem=symbol('h4gemm',3,5)
P=50432
def nz(x):
    assert x.ndim==2
    return torch_npu.npu_format_cast(x,29)
def matrix(d,b,m,mode,begin=0,end=None,out=None,stream=None):
    assert m in (16384,24576,32768,49152) and d.is_contiguous() and d.dtype==b.dtype==torch.bfloat16
    assert torch_npu.get_npu_format(d)==2 and torch_npu.get_npu_format(b)==29
    dw=mode>=10
    assert mode in (0,1,2,3,4,5,6,7,10,11,12,13,14,15,16,17,18)
    assert b.shape==(m if dw else P,768)
    assert d.shape[-1]%256==0 and d.numel()==((P+d.size(-1)-1)//d.size(-1))*d.size(-1)*m
    total=P if dw else m
    end=total if end is None else end
    assert 0<=begin<end<=total and begin%256==end%256==0
    if mode in (4,5,7):assert (end-begin)%2048==begin%2048==0
    out=d.new_empty((total,768)) if out is None else out
    assert out.is_contiguous() and out.shape==(total,768) and out.dtype==d.dtype
    stream=stream or torch.npu.current_stream()
    gem(stream.npu_stream,24,d.data_ptr(),b.data_ptr(),out.data_ptr(),m,d.size(-1),begin,end,mode)
    return out

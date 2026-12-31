"""Fixed-shape attention projection and add-RMS, with the native BF16 boundaries."""
import torch,torch_npu
from epilogues import compatible,symbol
project=symbol('ar20',7,2)
def run(a,w,x,policy,check=False):
    m=x.size(1)
    assert m in (16384,24576,32768,49152) and policy in range(8)
    assert x.shape==a.shape==(1,m,768) and w.shape==(768,768)
    assert all(compatible(v) and v.device==x.device for v in (x,a,w))
    t,h,y=[torch.empty_like(x) for _ in range(3)]
    inv=x.new_empty((1,m,1),dtype=torch.float32)
    project(torch.npu.current_stream().npu_stream,24,
            *(v.data_ptr() for v in (a,w,x,t,h,y,inv)),m,policy)
    return (y,inv,h,t) if check else (y,inv,h)

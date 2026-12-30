"""QKV output epilogue on the saved BF16 projection."""
from epilogues import symbol,compatible
import torch,torch_npu
op=symbol('av4proj',10,2)
def mixed(x,w,c,s,ve,mode,transpose=True):
    m=x.size(1)
    assert m in (16384,32768,49152) and x.shape==(1,m,768) and w.shape==(2304,768)
    assert c.shape==s.shape and c.size(0)>=m and c.size(1)==128
    assert all(compatible(v) and v.device==x.device for v in (x,w,c,s))
    assert ve is None or (compatible(ve) and ve.numel()==m*768 and ve.device==x.device)
    assert mode in range(8)
    z=x.new_empty((m,2304))
    q,k,v=[x.new_empty((1,m,6,128)) for _ in range(3)]
    stat=x.new_empty((2,3,m,2),dtype=torch.float32)
    op(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),z.data_ptr(),c.data_ptr(),s.data_ptr(),
        ve.data_ptr() if ve is not None else None,q.data_ptr(),k.data_ptr(),v.data_ptr(),stat.data_ptr(),m,mode)
    if transpose:stat=stat.transpose(1,2).contiguous().view(2,m,6,1)
    return z,stat,q,k,v


from epilogues import symbol,compatible,dense_storage
import torch
import torch_npu
rw=symbol('rows',5,2)
def rows(x,z,mode,a=None,skip=None,blocks=48):
    assert 0<=mode<=6
    d=128 if mode in (5,6) else 768
    m=x.numel()//d
    assert x.size(-1)==d and x.shape==z.shape and compatible(z) and m%(48 if d==128 else 8)==0
    if mode==6:
        assert x.ndim==4 and x.size(0)==1 and x.size(-2)==6 and x.stride()[1:]==(2304,128,1)
        assert x.device==z.device and x.dtype==z.dtype and x.data_ptr()%32==0 and dense_storage(x)
    else:assert compatible(x)
    if mode==3:assert skip is not None and skip.shape==x.shape and compatible(skip)
    if mode in (0,4):a=x.new_empty((m,1 if mode==0 else 6),dtype=torch.float32)
    assert a.dtype==torch.float32 and a.is_contiguous() and a.device==x.device and a.numel()==m*(6 if mode==4 else 1)
    y=torch.empty_like(z)
    rw(torch.npu.current_stream().npu_stream,blocks,x.data_ptr(),z.data_ptr(),skip.data_ptr() if skip is not None else None,a.data_ptr(),y.data_ptr(),m,mode)
    if mode in (0,4):return y,a
    return y

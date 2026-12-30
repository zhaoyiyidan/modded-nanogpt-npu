"""Mixed QKV weight, residual and normalization adjoints with strip completion."""
import torch
from epilogues import symbol,compatible
from joint12 import finish
_op=symbol('joint38',19,2)
CHOICES=[[1,1,0],[1,3,0],[1,6,0],[1,3,1],[1,6,1],[1,3,2],[1,6,2],[5,3,0],[5,6,0],[9,3,0],[9,6,0],[13,3,0],[13,6,0],[0,3,0],[0,6,0]]
def fused(dz,n,h,dn,ds,skip,inv,x,z,a,b,prev,mode,raw=False,stats=None):
    m=x.size(1)
    assert m in (32768,49152)
    assert x.shape==z.shape==n.shape==dn.shape==h.shape==skip.shape==(1,m,768)
    assert dz.shape==(m,2304) and ds.shape==(1,m,12) and inv.shape==(1,m,1)
    assert inv.dtype==torch.float32 and inv.device==x.device and inv.is_contiguous()
    assert a.dtype==b.dtype==x.dtype and a.numel()==b.numel()==1
    assert all(compatible(v) and v.device==x.device for v in (dz,n,h,dn,ds,skip,x,z))
    assert prev is None or (compatible(prev) and prev.device==x.device and prev.shape==x.shape)
    assert 0<=mode<len(CHOICES)
    dx,base=torch.empty_like(x),torch.empty_like(x)
    pa=x.new_empty(m*768//8192,dtype=torch.float32)
    pb=torch.empty_like(pa)
    args=[v.data_ptr() if v is not None else None for v in (h,dn,skip,inv,x,z,a,b,prev,dx,base,pa,pb)]
    main=torch.npu.current_stream()
    if stats is not None:
        assert stats.shape==(48,16) and stats.dtype==torch.int64 and stats.device==x.device and stats.is_contiguous()
    tmp=x.new_empty((25,2304,768),dtype=torch.float32)
    dw=x.new_empty((2304,768))
    _op(main.npu_stream,24,dz.data_ptr(),n.data_ptr(),tmp.data_ptr(),dw.data_ptr(),
        *args,ds.data_ptr(),None if stats is None else stats.data_ptr(),m,mode)
    if raw:return dx,base,pa,pb,dw
    da,db=finish(pa,pb,a,b,m)
    return dx,base,da,db,dw

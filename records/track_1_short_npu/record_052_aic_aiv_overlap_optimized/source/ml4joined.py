"""Tiled down projection residual and unit-RMS adjoint overlap."""
import torch,torch_npu
from av4mat import op as mm
from overlap import fork
from rowlib import rw
from epilogues import compatible

def tile_gemm(x,w,h,tile,s=None,skip=None,mode=3,inplace=True):
    # Forward calls this with just h, backward adds RMS statistics and skip.
    m=x.numel()//3072
    assert m in (16384,32768,49152) and m%tile==0 and tile%256==0
    assert x.shape[-1]==3072 and w.shape==(3072,768) and h.numel()==m*768 and h.shape[-1]==768
    assert all(map(compatible,(x,h))) and w.device==x.device==h.device and w.dtype==x.dtype
    assert (torch_npu.get_npu_format(w)==29 if mode%2 else compatible(w))
    if s is not None:
        assert s.is_contiguous() and s.numel()==m and s.dtype==torch.float32
        assert compatible(skip) and skip.shape==h.shape and s.device==x.device==skip.device
    tmp=torch.empty_like(h)
    dx=tmp if inplace else torch.empty_like(h)
    main,side=fork(x.device)
    x0,w0,t0,h0,y0=[a.data_ptr() for a in (x,w,tmp,h,dx)]
    if s is not None:
        s0,g0=s.data_ptr(),skip.data_ptr()
    else:
        tflat,zflat,yflat=[a.view(m,768) for a in (tmp,h,dx)]
    for i in range(0,m,tile):
        off=i*1536
        mm(main.npu_stream,24,x0+off*4,w0,t0+off,tile,3072,m,i,mode)
        side.wait_stream(main)
        if s is not None:
            # Every row is read exactly once before the same row is written.
            rw(side.npu_stream,48,h0+off,t0+off,g0+off,s0+i*4,y0+off,tile,3)
        else:
            with torch.npu.stream(side):
                torch.add(zflat[i:i+tile],tflat[i:i+tile],out=yflat[i:i+tile])
    main.wait_stream(side)
    return dx


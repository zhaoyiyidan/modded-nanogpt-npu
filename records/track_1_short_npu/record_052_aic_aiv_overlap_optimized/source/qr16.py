"""QKV output epilogue on the saved BF16 projection."""
from epilogues import symbol,compatible
import torch,torch_npu
from overlap import fork
from av4mat import op as mm
qr=symbol('qr16',8,4)
def restore(z,w,c,s,st,dq,dk,dv,shift,tile=4096,policy=0):
    assert policy in range(8)
    m=z.size(0)
    assert m in (16384,24576,32768,49152) and z.shape==(m,2304) and tile%256==m%tile==0
    assert w.shape==(2304,768) and torch_npu.get_npu_format(w)==29
    assert st.shape==(m//8,2,3,8,2) and st.is_contiguous() and st.dtype==torch.float32
    assert dq.shape==dk.shape==dv.shape==(1,m,6,128)
    assert all(compatible(v) and v.device==z.device for v in (z,c,s,dq,dk,dv))
    assert st.device==z.device==w.device and w.dtype==z.dtype
    dz=torch.empty_like(z)
    dx=z.new_empty((1,m,768))
    main,side=fork(z.device)
    side.wait_stream(main)
    z0,c0,s0,q0,k0,v0,st0,d0,w0,y0=[a.data_ptr() for a in (z,c,s,dq,dk,dv,st,dz,w,dx)]
    for i in range(0,m,tile):
        o=i*1536
        qr(side.npu_stream,48,z0+3*o,c0+i*256,s0+i*256,q0+o,k0+o,v0+o,st0+i*48,d0+3*o,tile,i,m,2*policy+int(shift))
        main.wait_stream(side)
        mm(main.npu_stream,24,d0+3*o,w0,y0+o,tile,2304,m,i,3)
    return dz,dx

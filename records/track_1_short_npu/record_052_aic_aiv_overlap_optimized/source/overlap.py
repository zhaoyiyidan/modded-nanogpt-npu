"""Two producer/consumer pipelines. Every allocation belongs to the main stream."""
import torch
from epilogues import vt,dc
from padhead import op,V
streams={}
def fork(dev):
    main=torch.npu.current_stream()
    if dev not in streams:streams[dev]=torch.npu.Stream()
    other=streams[dev]
    assert main!=other
    return main,other
def activation_grad(g,cp,r,tile):
    # Producer: native GEMM, consumer: ReLU-square adjoint.
    main,side=fork(g.device)
    m=g.numel()//768
    assert m%tile==0 and g.is_contiguous() and r.is_contiguous()
    dx=torch.empty_like(r)
    tmp=torch.empty_like(r)
    gx=g.view(m,768)
    buf=tmp.view(m,3072)
    out=dx.data_ptr()
    inp=r.data_ptr()
    for i in range(0,m,tile):
        target=buf[i:i+tile]
        torch.mm(gx[i:i+tile],cp.T,out=target)
        side.wait_stream(main)
        vt(side.npu_stream,48,inp+i*6144,target.data_ptr(),out+i*6144,tile*3072,3)
    main.wait_stream(side)
    return dx
def dex(g,z,y,s,wp,tile,direct=0):
    # Producer: vector CE adjoint, consumer: pure Cube dX.
    m=z.size(0)
    assert m%tile==0 and z.is_contiguous() and wp.shape==(V+128,768)
    main,side=fork(z.device)
    dz=z.new_empty((m,V+128))
    dx=z.new_empty((m,768))
    side.wait_stream(main)
    for i in range(0,m,tile):
        d=dz[i:i+tile]
        op(side.npu_stream,48,z.data_ptr()+i*V*2,y.data_ptr()+i*8,s.data_ptr()+i*4,g.data_ptr(),d.data_ptr(),tile)
        main.wait_stream(side)
        if direct:
            dc(main.npu_stream,24,d.data_ptr(),wp.data_ptr(),dx[i:].data_ptr(),tile,768,V+128,7)
        else:
            torch.mm(d,wp,out=dx[i:i+tile])
    return dz,dx

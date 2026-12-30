"""Record 50 MLP microkernels. All buffers allocated by the main stream."""
import torch,torch_npu
from epilogues import vt,dc
from overlap import fork
from rowlib import rw

def nz(w):
    return torch_npu.npu_format_cast(w,29)

def up(x,fc,tile=0,mode=6):
    # Fixpipe applies ReLU in BF16. Store its result for backward and
    # launch a separate square on contiguous rows of the completed tile.
    m=x.numel()//768
    tile=tile or m
    assert m%tile==0 and tile%128==0
    main,side=fork(x.device)
    x=x.view(m,768)
    r=x.new_empty((m,3072))
    p=torch.empty_like(r)
    for i in range(0,m,tile):
        dc(main.npu_stream,24,x[i:].data_ptr(),fc.data_ptr(),r[i:].data_ptr(),tile,3072,768,mode)
        side.wait_stream(main)
        vt(side.npu_stream,48,r[i:].data_ptr(),None,p[i:].data_ptr(),tile*3072,2)
    main.wait_stream(side)
    return p,r

def dr_overwrite(g,cp,r,tile=4096):
    # raw vtail is per element. No read dependency on any other output,
    # so the freshly written dP can become dR in place for each tile.
    m=g.numel()//768
    assert m%tile==0
    main,side=fork(g.device)
    z=g.view(m,768)
    out=g.new_empty((m,3072))
    x=r.data_ptr()
    for i in range(0,m,tile):
        buf=out[i:i+tile]
        torch.mm(z[i:i+tile],cp.T,out=buf)
        side.wait_stream(main)
        vt(side.npu_stream,48,x+i*6144,buf.data_ptr(),buf.data_ptr(),tile*3072,3)
    main.wait_stream(side)
    return out

def down(p,cp,h,tile):
    if not tile:
        return h+(p@cp)
    m=h.numel()//768
    main,side=fork(h.device)
    assert m%tile==0
    out=torch.empty_like(h)
    y=out.view(m,768)
    z=h.view(m,768)
    x=p.view(m,3072)
    for i in range(0,m,tile):
        buf=y[i:i+tile]
        torch.mm(x[i:i+tile],cp,out=buf)
        side.wait_stream(main)
        with torch.npu.stream(side):
            torch.add(z[i:i+tile],buf,out=buf)
    main.wait_stream(side)
    return out

def adj(p,n,h,s,dr,g,fc,order=0):
    # Once dN is available the RMS adjoint has no dependencies on dFC
    # or dProj. Scope the cross-stream synchronization to this block.
    m=g.numel()//768
    main,side=fork(g.device)
    dx=torch.empty_like(g)
    gg=g.view(m,768)
    nn=n.view(m,768)
    if order==1:gp=p.view(m,3072).T@gg
    elif order==2:gf=dr.view(m,3072).T@nn
    gn=(dr@fc).view_as(g)
    side.wait_stream(main)
    rw(side.npu_stream,48,h.data_ptr(),gn.data_ptr(),g.data_ptr(),s.data_ptr(),dx.data_ptr(),m,3)
    if order!=1:gp=p.view(m,3072).T@gg
    if order!=2:gf=dr.view(m,3072).T@nn
    main.wait_stream(side)
    return dx,gf,gp


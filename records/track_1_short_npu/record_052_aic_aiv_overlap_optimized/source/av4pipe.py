"""Tiled QKV projection and adjoint with exact RMSNorm + split-half RoPE.

All temporary storage is allocated by the current stream. The consumer
stream waits on producers and rejoins the current stream before return.
"""
import torch, torch_npu
from overlap import fork
from qrot import op as qr
from gatepath import op as gateadd
from rowlib import rw
from residual import op as res

def project(x,w,c,s,ve,tile):
    """Return packed QKV, [tile,role,head] stats and dense q,k,v. w is scaled."""
    m=x.numel()//768
    tile=tile or m
    assert m%tile==0 and tile%8==0
    main,side=fork(x.device)
    if m==tile: side=main
    z=x.new_empty((m,2304))
    q,k,v=[x.new_empty((1,m,6,128)) for _ in range(3)]
    stats=x.new_empty((m//tile,2,tile,6,1),dtype=torch.float32)
    x2=x.view(m,768)
    wt=w.T
    c0,s0,q0,k0,v0,st0=[a.data_ptr() for a in (c,s,q,k,v,stats)]
    ve0=ve.data_ptr() if ve is not None else None
    for i in range(0,m,tile):
        block=z[i:i+tile]
        torch.mm(x2[i:i+tile],wt,out=block)
        if side is not main:side.wait_stream(main)
        o=i*1536
        qr(side.npu_stream,48,block.data_ptr(),c0+i*256,s0+i*256,
           q0+o,k0+o,v0+o,st0+i*48,ve0+o if ve0 is not None else None,tile,int(ve is not None))
    if side is not main:main.wait_stream(side)
    return z,stats,q,k,v

def restore(z,w,c,s,stats,dq,dk,dv,pipe=True):
    """Compute the interleaved QKV gradient and multiply it by the scaled weight."""
    m=z.numel()//2304
    tile=stats.shape[2]
    assert stats.shape==(m//tile,2,tile,6,1)
    dz=torch.empty_like(z)
    main,side=fork(z.device)
    if not pipe or m==tile:side=main
    else:side.wait_stream(main)
    dx=z.new_empty((m,768))
    z0,c0,s0,q0,k0,v0,st0,d0=[a.data_ptr() for a in (z,c,s,dq,dk,dv,stats,dz)]
    for i in range(0,m,tile):
        o=i*1536
        qr(side.npu_stream,48,z0+3*o,c0+i*256,s0+i*256,q0+o,k0+o,v0+o,st0+i*48,d0+3*o,tile,2)
        if side is not main:
            main.wait_stream(side)
            torch.mm(dz[i:i+tile],w,out=dx[i:i+tile])
    if side is main:torch.mm(dz,w,out=dx)
    return dz,dx.view(1,m,768)

def post(dx,ds,h,invrms,skip,x,x0,a,b,dz,n,concurrent):
    """Schedule dW independently from gate + pre-attention RMS + residual dx."""
    m=n.size(1)
    main,side=fork(n.device)
    if not concurrent: side=main
    g=torch.empty_like(h)
    y,d,pa,pb=[torch.empty_like(h) for _ in range(4)]
    if side is not main:side.wait_stream(main)
    gateadd(side.npu_stream,48,ds.data_ptr(),dx.data_ptr(),m)
    rw(side.npu_stream,48,h.data_ptr(),dx.data_ptr(),skip.data_ptr(),invrms.data_ptr(),g.data_ptr(),m,3)
    res(side.npu_stream,48,x.data_ptr(),x0.data_ptr(),a.data_ptr(),b.data_ptr(),g.data_ptr(),
        y.data_ptr(),d.data_ptr(),pa.data_ptr(),pb.data_ptr(),m*768,1)
    dw=dz.view(m,2304).T@n.view(m,768)
    if side is not main:main.wait_stream(side)
    return y,d,pa.sum((0,1,2)).reshape_as(a),pb.sum((0,1,2)).reshape_as(b),dw


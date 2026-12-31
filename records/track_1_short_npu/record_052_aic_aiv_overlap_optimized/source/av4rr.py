"""Join residual weighting and unit-gamma pre-attention norm in the adjoint."""
import torch,torch_npu
from epilogues import symbol,compatible
from residual import op as res,suitable
from rowlib import rows
op=symbol('av4rr',13,1)

def joint(h,dn,skip,inv,x,z,a,b,prev=None):
    assert h.shape==dn.shape==skip.shape==x.shape==z.shape==(1,h.size(1),768)
    assert inv.shape==(1,h.size(1),1) and inv.dtype==torch.float32 and inv.is_contiguous()
    assert all(map(compatible,(h,dn,skip,x,z))) and h.size(1)%8==0
    assert a.numel()==b.numel()==1 and a.dtype==b.dtype==x.dtype
    assert prev is None or (compatible(prev) and prev.shape==h.shape)
    dx,dz,pa,pb=[torch.empty_like(x) for _ in range(4)]
    op(torch.npu.current_stream().npu_stream,48,*[t.data_ptr() for t in (h,dn,skip,inv,x,z,a,b)],
       prev.data_ptr() if prev is not None else None,dx.data_ptr(),dz.data_ptr(),pa.data_ptr(),pb.data_ptr(),x.size(1))
    return dx,dz,pa.sum((0,1,2)).reshape_as(a),pb.sum((0,1,2)).reshape_as(b)

def reference(h,dn,skip,inv,x,z,a,b,prev=None):
    dh=rows(h,dn,3,inv,skip)
    dx,dz,pa,pb=[torch.empty_like(x) for _ in range(4)]
    res(torch.npu.current_stream().npu_stream,48,x.data_ptr(),z.data_ptr(),a.data_ptr(),b.data_ptr(),
        dh.data_ptr(),dx.data_ptr(),dz.data_ptr(),pa.data_ptr(),pb.data_ptr(),x.numel(),1)
    da,db=pa.sum((0,1,2)).reshape_as(a),pb.sum((0,1,2)).reshape_as(b)
    if prev is not None:dz=prev+dz
    return dx,dz,da,db

class Joint(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,z,a,b,gamma,fused=False):
        if fused:
            from rr5 import forward
            n,h,inv=forward(x,z,a,b,3)
        else:
            h=torch.empty_like(x)
            res(torch.npu.current_stream().npu_stream,48,x.data_ptr(),z.data_ptr(),a.data_ptr(),b.data_ptr(),
                None,h.data_ptr(),None,None,None,h.numel(),0)
            n,inv=torch_npu.npu_rms_norm(h,gamma,epsilon=1e-6)
        ctx.save_for_backward(h,inv,x,z,a,b)
        ctx.set_materialize_grads(False)
        return n,h,z
    @staticmethod
    def backward(ctx,dn,skip,prev):
        h,inv,x,z,a,b=ctx.saved_tensors
        dn=dn.contiguous() if dn is not None else torch.zeros_like(h)
        skip=skip.contiguous() if skip is not None else torch.zeros_like(h)
        if prev is not None:prev=prev.contiguous()
        return (*joint(h,dn,skip,inv,x,z,a,b,prev),None,None)[:len(ctx.needs_input_grad)]

def install(ns,state,hits,trace):
    orig=ns['fused_residual_scale']
    fork=ns['r50_fork']
    gamma_fn=ns['_get_rms_gamma']
    def start(x,z,a,b,layer):
        if ('avrr' in state['opts'] and layer!=6 and torch.is_grad_enabled() and x.requires_grad and
                x.size(1) in (16384,24576,32768,49152) and x.shape==(1,x.size(1),768) and suitable(x,z,a,b)):
            gamma=gamma_fn(768,x.dtype,x.device)
            if not gamma.requires_grad:
                if trace:hits['avrr']+=1
                fused='rr5' in state['opts']
                if trace and fused:hits['rr5']+=1
                n,h,zout=Joint.apply(x,z,a,b,gamma,fused)
                return (n,h),zout
        return orig(x,z,a,b),z
    ns['r50_start_res']=start
    ns['r50_fork']=lambda x: x if isinstance(x,tuple) else fork(x)

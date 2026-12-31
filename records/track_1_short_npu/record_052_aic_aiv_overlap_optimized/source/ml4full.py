"""Record 50 training MLP with fused add-RMS adjoint after the input GEMM."""
import torch,torch_npu
from epilogues import compatible
from ml4prefetch import project,short_adjoint
from ml4 import dr_overwrite
from ml4joined import tile_gemm
from ml4reduce import reduce_rows

def suited(x,t,gamma,mlp):
    return (mlp is not None and torch.is_grad_enabled() and x.requires_grad and
        x.shape==t.shape==(1,x.size(1),768) and x.size(1) in (16384,24576,32768,49152) and
        mlp.c_fc.shape==mlp.c_proj.shape==(3072,768) and not gamma.requires_grad and
        x.device==t.device==gamma.device==mlp.c_fc.device==mlp.c_proj.device and
        all(map(compatible,(x,t,mlp.c_fc,mlp.c_proj))))

class NormMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,t,gamma,fc,cp,wave=False,l1=False,rms15=False,wo=None,so=None,output_dw=None,policy=0,gx=None,gw=None):
        ctx.rms15=rms15
        ctx.wave=wave
        ctx.l1=l1
        ctx.output_dw=output_dw
        if wo is not None:
            from ar20 import run
            more=()
            if gx is not None:
                # Same BF16 gate as FastGate. Keep both inputs in this
                # autograd node to enable the overlapping reverse pass.
                from av4gate import apply
                y=t.view(1,-1,6,128)
                gate=torch.sigmoid(torch.nn.functional.linear(gx,gw))
                t=apply(y,gate).view_as(t)
                more=(y,gx,gw,gate)
            scaled=so*wo
            n,s,h=run(t,scaled,x,policy)
            reserved=(t,wo,so,scaled,*more)
        else:
            n,s,h=torch_npu.npu_add_rms_norm(x,t,gamma,1.e-6)
            reserved=()
        if l1>=2:
            import ml40
            p,r=ml40.up(n,fc,0,int(n.size(1)!=32768))
        elif l1:
            from ml4l1 import stationary
            p,r=stationary(n,fc)
        else:
            p,r=project(n,fc)
        ctx.save_for_backward(n,s,h,fc,cp,p,r,*reserved)
        if n.size(1)>=32768:cp=torch_npu.npu_format_cast(cp.clone(),29)
        if l1>=2:return ml40.down(p,cp,h)
        return reduce_rows(p,cp,h)
    @staticmethod
    def backward(ctx,g):
        n,s,h,fc,cp,p,r,*reserved=ctx.saved_tensors
        g=g.contiguous()
        m=n.size(1)
        if ctx.l1>=2:
            import ml40
            dr=ml40.up(g,cp,0,7,r)[0]
        elif ctx.l1:
            from ml4l1 import stationary
            dr=stationary(g,cp,r)
        elif m==16384:dr=short_adjoint(g,cp,r)
        else:dr=dr_overwrite(g,cp,r,8192)
        if ctx.l1>=2:
            gp=ml40.dw(p,g,ctx.l1==3)
        elif ctx.wave:
            from ml4weight import weight_grad
            gp=weight_grad(p,g)
        else:
            gp=p.view(m,3072).T@g.view(m,768)
        if m>=32768:fc=torch_npu.npu_format_cast(fc.clone(),29)
        if ctx.l1>=2:
            dx=ml40.dx(dr,fc,h,s,g)
        elif ctx.rms15:
            from reduce15 import dx as finish
            dx=finish(dr,fc,h,g,s,3)
        else:
            dx=tile_gemm(dr,fc,h,4096 if m==16384 else 8192,s,g,2 if m==16384 else 3,True)
        if ctx.l1>=2:gf=ml40.dw(dr,n,ctx.l1==3)
        else:gf=weight_grad(dr,n) if ctx.wave else dr.view(m,3072).T@n.view(m,768)
        if reserved:
            t,wo,so,scaled,*gated=reserved
            dt=dx@scaled
            extra=()
            if gated:
                from gate39 import run
                y,gx,gw,gate=gated
                gy,dg,dw=run(dt.view_as(y),y,gate,dx,t,{16384:-3,24576:7,32768:7,49152:9}[m])
                dgw=dg.view(m,6).T@gx.view(m,12)
                dgx=torch.nn.functional.linear(dg,gw.T)
                dt=gy.view_as(t)
                extra=(dgx,dgw)
            else:
                dw=ctx.output_dw(dx.view(m,768),t.view(m,768))
            return dx,dt,None,gf,gp,None,None,None,so*dw,(dw*wo).sum().reshape_as(so),None,None,*extra
        return (dx,dx,None,gf,gp,None,None,None)[:len(ctx.needs_input_grad)]

def install(ns,state,hits,trace):
    def join(x,t,gamma,mlp):
        projection=()
        if isinstance(t,tuple):
            t,wo,so,policy,*gated=t
            assert not gated or (len(gated)==2 and 'gate39' in state['opts'])
            assert 'ar20' in state['opts'] and suited(x,t,gamma,mlp)
            projection=(wo,so,ns['r50_dw'],policy,*gated)
        if 'mljoin' not in state['opts'] or not suited(x,t,gamma,mlp):
            return None
        if trace:hits['mljoin']+=1
        wave='mlwave' in state['opts'] and (x.size(1)>=32768 or 'ml6' in state['opts'])
        if 'ml40' in state['opts']:
            assert wave and 'mll1' in state['opts'] and 'rms15' not in state['opts']
            if trace:hits['ml40_'+str(x.size(1))]+=1
            local='ml46' in state['opts'] and x.size(1)==32768
            if trace and local:hits['ml46']+=2
            return NormMLP.apply(x,t,gamma,mlp.c_fc,mlp.c_proj,True,2+int(local),False,*projection)
        if trace and wave and x.size(1)==16384:hits['ml6']+=1
        if trace and wave:hits['mlwave']+=1
        l1='mll1' in state['opts']
        if trace and l1:hits['mll1']+=1
        if trace and l1 and 'ml9up' in state['opts']:hits['ml9up']+=1
        reduce='rms15' in state['opts'] and x.size(1)>=32768
        if trace and reduce:hits['rms15']+=1
        return NormMLP.apply(x,t,gamma,mlp.c_fc,mlp.c_proj,wave,l1,reduce,*projection)
    ns['r50_norm_mlp']=join

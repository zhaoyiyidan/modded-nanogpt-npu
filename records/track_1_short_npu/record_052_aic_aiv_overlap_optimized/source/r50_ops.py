"""Record 50 only. Frozen unit RMS scale, 6 heads, 768 model width, BF16.
No trainable state. All new paths reuse the canonical parameter names and shapes.
"""
import os
import torch
import torch_npu
import torch.nn.functional as F
from collections import Counter
from epilogues import symbol,compatible,dense_storage,Activation,Mixed,Project,mix,tail
from rowlib import rows

_dact=symbol('dact',4,2)
_c3=symbol('coda3',6,2)
_trace=os.environ.get('R50_CHECK')=='1'
hits=Counter()
def dact(g,cp,r,variant=0):
    m=g.numel()//768
    assert g.size(-1)==768 and m%128==0 and cp.shape==(3072,768)
    assert r.shape==(*g.shape[:-1],3072) and all(map(compatible,(g,cp,r)))
    dr=torch.empty_like(r)
    _dact(torch.npu.current_stream().npu_stream,24,g.data_ptr(),cp.data_ptr(),r.data_ptr(),
           dr.data_ptr(),m,variant)
    return dr
def down_add(p,cp,z):
    m=z.numel()//768
    assert m%128==0 and z.size(-1)==768 and cp.shape==(3072,768)
    assert p.shape==(*z.shape[:-1],3072) and all(map(compatible,(p,cp,z)))
    y=torch.empty_like(z)
    _c3(torch.npu.current_stream().npu_stream,24,p.data_ptr(),cp.data_ptr(),y.data_ptr(),y.data_ptr(),
        z.data_ptr(),None,m,3)
    return y

class MLPResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx,n,h,fc,cp,down,back,flags):
        if 'mll1' in flags and n.numel()//768 in (16384,24576,32768,49152):
            from ml4l1 import stationary
            p,r=stationary(n,fc)
            if _trace:hits['mll1_res']+=1
        elif 'mlpre' in flags:
            from ml4prefetch import project
            p,r=project(n,fc)
            if _trace:hits['mlpre']+=1
        else:p,r=mix(n,fc)
        ctx.save_for_backward(n,fc,cp,p,r)
        ctx.back=back
        ctx.flags=flags
        if 'mlnz' in flags and n.numel()>=32768*768:
            cp=torch_npu.npu_format_cast(cp.clone(),29)
        if 'mlred' in flags:
            from ml4reduce import reduce_rows
            if _trace:hits['mlred']+=1
            return reduce_rows(p,cp,h)
        return down_add(p,cp,h) if down else h+(p@cp)
    @staticmethod
    def backward(ctx,g):
        n,fc,cp,p,r=ctx.saved_tensors
        g=g.contiguous()
        use_dact = ctx.back and os.environ.get('R50_DACT','1')=='1'
        if ctx.back==3 and compatible(g) and g.numel()%(4096*768)==0:
            from overlap import activation_grad
            if _trace:hits['actpipe']+=1
            if 'mll1' in ctx.flags and g.numel()//768 in (16384,24576,32768,49152):
                from ml4l1 import stationary
                dr=stationary(g,cp,r)
                if _trace:hits['mll1_res_grad']+=1
            elif 'mlpre' in ctx.flags and g.numel()==16384*768:
                from ml4prefetch import short_adjoint
                dr=short_adjoint(g,cp,r)
                if _trace:hits['mlshort']+=1
            elif 'mlin' in ctx.flags and g.numel()%(8192*768)==0:
                from ml4 import dr_overwrite
                dr=dr_overwrite(g,cp,r,8192).view_as(r)
                if _trace:hits['mlin']+=1
            else:dr=activation_grad(g,cp,r,int(os.environ.get('R50_MTILE','4096')))
        elif use_dact and compatible(g):
            if _trace:hits['dact']+=1
            dr=dact(g,cp,r,ctx.back-1)
        elif ctx.back and compatible(g):
            if _trace:hits['dact_fallback']+=1
            dr=tail(r,g@cp.T,3)
        elif compatible(g):dr=tail(r,g@cp.T,3)
        else:dr=(r*(g@cp.T))*2
        use_wave='mlwave' in ctx.flags and (n.numel()>=32768*768 or 'ml6' in ctx.flags)
        if use_wave:
            from ml4weight import weight_grad
            gcp=weight_grad(p,g)
        else:gcp=p.reshape(-1,3072).T@g.reshape(-1,768)
        if 'mlnz' in ctx.flags and n.numel()>=32768*768:
            if _trace:hits['mlnz']+=1
            fc=torch_npu.npu_format_cast(fc.clone(),29)
        if 'mlred' in ctx.flags:
            from ml4reduce import reduce_rows
            gn=reduce_rows(dr,fc)
        else:gn=dr@fc
        gfc=weight_grad(dr,n) if use_wave else dr.reshape(-1,3072).T@n.reshape(-1,768)
        return gn,g,gfc,gcp,None,None,None

def can_strided(x):
    return x.ndim==4 and x.size(0)==1 and x.shape[-2:]==(6,128) and x.stride()[1:]==(2304,128,1) and (
        x.device.type=='npu' and x.dtype==torch.bfloat16 and x.data_ptr()%32==0
        and dense_storage(x) and x.device.index==torch.npu.current_device())
def norm_mode(x):
    if x.size(-1)==768 and x.numel()%(768*8)==0 and compatible(x):return 2
    if x.size(-1)==128 and x.numel()%(128*48)==0:
        if can_strided(x):return 6
        if compatible(x):return 5
    return 0

class UnitRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,gamma,mode):
        n,s=torch_npu.npu_rms_norm(x,gamma,epsilon=1e-6)
        ctx.save_for_backward(x,s,gamma)
        ctx.mode=mode
        return n
    @staticmethod
    def backward(ctx,g):
        x,s,gamma=ctx.saved_tensors
        g=g.contiguous()
        if compatible(g) and s.is_contiguous() and s.dtype==torch.float32:
            if _trace:hits['rms_dx_'+str(ctx.mode)]+=1
            return rows(x,g,ctx.mode,s),None,None
        if _trace:hits['rms_dx_fallback']+=1
        return torch_npu.npu_rms_norm_backward(g,x,gamma,s)[0],None,None

class ForkRMS(torch.autograd.Function):
    """Accumulate the identity branch in the already-rounded RMS adjoint."""
    @staticmethod
    def forward(ctx,x,gamma):
        n,s=torch_npu.npu_rms_norm(x,gamma,epsilon=1e-6)
        ctx.save_for_backward(x,s,gamma)
        return n,x
    @staticmethod
    def backward(ctx,g,skip):
        x,s,gamma=ctx.saved_tensors
        g,skip=g.contiguous(),skip.contiguous()
        if compatible(g) and compatible(skip) and s.is_contiguous() and s.dtype==torch.float32:
            if _trace:hits['fork_dx']+=1
            return rows(x,g,3,s,skip),None
        return torch_npu.npu_rms_norm_backward(g,x,gamma,s)[0]+skip,None

class AddUnitRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,t,gamma,epsilon):
        n,s,h=torch_npu.npu_add_rms_norm(x,t,gamma,epsilon)
        ctx.save_for_backward(h,s,gamma)
        return n,h
    @staticmethod
    def backward(ctx,g,skip):
        h,s,gamma=ctx.saved_tensors
        g=g.contiguous()
        skip=skip.contiguous()
        if (norm_mode(h)==2 and compatible(g) and compatible(skip)
                and s.is_contiguous() and s.dtype==torch.float32):
            if _trace:hits['add_rms_dx']+=1
            dx=rows(h,g,3,s,skip)
        else:
            if _trace:hits['add_rms_dx_fallback']+=1
            dx=torch_npu.npu_rms_norm_backward(g,h,gamma,s)[0]+skip
        return dx,dx,None,None

def configure(ns,mode):
    # The only valid gamma is the canonical non-trainable cache of ones.
    gamma_fn=ns['_get_rms_gamma']
    ref_norm=ns['norm']
    ref_add=ns['fused_add_rms_norm']
    choices={'base','vt','cube','mix','mixadd','dual','dualadd','dual2','dual2add','b3','brow'}
    state={}
    def set_mode(text):
        item,*opts=text.split('+')
        extras={'mlpre','avrr','fa4','avmixed','mlred','avsmear','h4','fa4fast','mljoin','hs','avembed','avlarge','mlwave','fa4pack'}
        extras.update(('mll1','avadam','adam1536','avrows','rowtwo','rowshare','rowlong','fa4tuned'))
        extras.update(('fa4ping','fa4early','fastio','hproj','hcann','aq5'))
        extras.update(('h6mid','slab','h7','rr5','ml6','aq6','ml8','hp7','joined10','ml9up','ar20','h13','val14','head768','sum12','qr16','rms15'))
        extras.update(('fa27','fa27split','h33','ml34','val25'))
        extras.update(('joint38','gate39','gshort','ml40','ml46','h43'))
        if 'ml46' in opts:assert 'ml40' in opts
        if 'h43' in opts:assert 'h33' in opts
        if 'ml40' in opts:assert {'ml34','ml9up','ar20','mll1'}<=set(opts)
        if 'joint38' in opts:assert 'sum12' in opts
        if 'gate39' in opts:assert {'ar20','avgate','ml34'}<=set(opts)
        if 'gshort' in opts:assert 'gate39' in opts
        if 'fa27' in opts:assert 'fa4early' in opts
        if 'fa27split' in opts:assert 'fa27' in opts
        if 'val25' in opts:assert {'rr5','aq6','ar20','mljoin','val14'}<=set(opts)
        if 'h33' in opts:assert 'hp7' in opts and 'h13' not in opts
        if 'ml34' in opts:assert 'ml8' in opts
        if 'sum12' in opts:assert 'joined10' in opts
        if 'qr16' in opts:assert 'aq6' in opts
        if 'ar20' in opts:assert 'mljoin' in opts and 'mlwave' in opts
        if 'h13' in opts:assert 'hp7' in opts
        if 'rms15' in opts:assert 'mljoin' in opts
        if 'joined10' in opts:assert set(('aq6','ml8','ml6','slab','rr5','avrr','splitw'))<=set(opts)
        assert item in choices and set(opts)<={'norm','qk','shift','fastb','ce','res','pipe','gate','pad','actpipe','qrot','fork','splitw','qpack','nzsss','mlin','mlnz','avfront','avgate'}|extras,text
        assert 'mlnz' not in opts or item=='dual2'
        assert 'pad' not in opts or 'pipe' in opts
        assert 'nzsss' not in opts or 'pad' in opts
        assert not set(opts).intersection(('splitw','qpack','qrot')) or 'gate' in opts
        state.update(name=item,opts=set(opts))
        from ml4weight import use_slab
        use_slab('slab' in state['opts'],'ml6' in state['opts'],'ml8' in state['opts'])
        from ml4weight import select_strips
        select_strips('ml34' in state['opts'],hits if _trace else None)
        from ml4l1 import use_streaming
        use_streaming('ml9up' in state['opts'])
        if 'aq6' in state['opts']:
            import aq6
            aq6.use_pair('qr16' in state['opts'],hits if _trace else None)
    set_mode(mode)
    ns['r50_fastio']=lambda:'fastio' in state['opts']
    def norm(x):
        active=('qk' if x.size(-1)==128 else 'norm') in state['opts']
        m=norm_mode(x) if active and torch.is_grad_enabled() and x.requires_grad else 0
        if m:
            gamma=gamma_fn(x.size(-1),x.dtype,x.device)
            if not gamma.requires_grad:return UnitRMS.apply(x,gamma,m)
        return ref_norm(x)
    def fork_norm(x):
        if 'fork' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and norm_mode(x)==2:
            gamma=gamma_fn(768,x.dtype,x.device)
            if not gamma.requires_grad:return ForkRMS.apply(x,gamma)
        return norm(x),x
    def splitw(w,scales):
        if 'splitw' in state['opts']:
            if _trace:hits['splitw']+=1
            a,b=w.split((2304,768),dim=0)
            u,v=scales.unbind(0)
            return a,b,u,v
        return w[:2304],w[2304:],scales[0],scales[1]
    ns.update(r50_fork=fork_norm,r50_split=splitw)
    def add(x,t,gamma,epsilon=1e-6):
        if ('norm' in state['opts'] and torch.is_grad_enabled() and not gamma.requires_grad
                and gamma is gamma_fn(x.size(-1),x.dtype,x.device) and x.size(-1)==768):
            return AddUnitRMS.apply(x,t,gamma,epsilon)
        return ref_add(x,t,gamma,epsilon)
    def mlp(h,n,mlp_module):
        kind=state['name']
        # For B, attention-bearing blocks return via r50_bchain above the MLP.
        # Keep the single block without attention exactly as in the reference.
        if kind in ('base','b3','brow'):return h+mlp_module(n)
        fc,cp=mlp_module.c_fc,mlp_module.c_proj
        if not (n.size(-1)==768 and n.numel()%(128*768)==0 and n.shape==h.shape and
                fc.shape==cp.shape==(3072,768) and all(map(compatible,(h,n,fc,cp)))):
            if _trace:hits['mlp_fallback']+=1
            return h+mlp_module(n)
        if _trace:hits['mlp_'+kind]+=1
        if kind=='vt':p=Activation.apply(F.linear(n,fc))
        elif kind=='cube':p=Project.apply(n,fc)
        elif kind=='mix':p=Mixed.apply(n,fc)
        else:
            back=(2 if kind.startswith('dual2') else 1) if kind.startswith('dual') else 0
            if 'actpipe' in state['opts']:back=3
            return MLPResidual.apply(n,h,fc,cp,kind.endswith('add'),back,state['opts'])
        return h+(p@cp)
    def key(k):
        from key import apply_key
        if _trace:hits['shift' if compatible(k) and 'shift' in state['opts'] else 'shift_fallback']+=1
        return apply_key(k,'shift' in state['opts'],int(os.environ.get('R50_KEY','0')))
    def softcap(x,y):
        if 'ce' in state['opts']:
            from ce_ops import SmallCE,usable
            if usable(x,y):
                if _trace:hits['ce']+=1
                return SmallCE.apply(x,y)
            if _trace:hits['ce_fallback']+=1
        return ns['FusedSoftcapCrossEntropy'].apply(x,y)
    ns.update(norm=norm,fused_add_rms_norm=add,r50_mlp=mlp,r50_set_mode=set_mode,r50_key=key,r50_ce=softcap)
    def head(x,layer,y):
        if 'pipe' in state['opts']:
            from phead import suitable,ProjectCE
            if suitable(x,layer.weight,y):
                if 'hproj' in state['opts']:
                    from head5 import ProjectHead
                    if _trace:hits['hproj']+=1
                    if 'h7' in state['opts']:
                        if _trace and 'h13' not in state['opts'] and 'h33' not in state['opts']:
                            hits['h7_'+str(y.numel())]+=1
                        if 'hp7' in state['opts']:
                            if _trace:hits['hp7']+=1
                            wide='head768' in state['opts']
                            if wide and _trace:hits['head768']+=1
                            grad=2
                            # h7grad is faster on the 24576-token CE slab. Keep
                            # h33/h43 only for the other calibrated shapes.
                            if y.numel()==24576:
                                grad=2
                            elif 'h33' in state['opts']:
                                if _trace:hits['h37_'+str(y.numel())]+=1
                                grad=5 if 'h43' in state['opts'] else 4
                                if _trace and grad==5 and y.numel()==16384:hits['h43']+=1
                            if 'h13' in state['opts'] and y.numel() in {16384:10,24576:13,32768:13,49152:44}:
                                if _trace:hits['h13']+=1
                                grad=3
                            return ProjectHead.apply(x,layer.weight,y,768 if wide or y.numel()==16384 else 1024,12,grad)
                        return ProjectHead.apply(x,layer.weight,y,512,4,2)
                    alternative='h6mid' in state['opts'] and y.numel()==32768
                    if _trace and alternative:hits['h6mid']+=1
                    return ProjectHead.apply(x,layer.weight,y,512,-1 if 'hcann' in state['opts'] else 4,int(alternative))
                if 'hs' in state['opts'] and y.numel()==16384:
                    from hs import Short
                    if _trace:hits['hs']+=1
                    return Short.apply(x,layer.weight,y,int(os.environ.get('R50_TILE',1024)))
                if 'h4' in state['opts'] and y.numel() in (24576,32768,49152):
                    from hp import Head
                    if _trace:hits['h4']+=1
                    return Head.apply(x,layer.weight,y,int(os.environ.get('R50_TILE',1024)))
                if 'nzsss' in state['opts']:
                    from nzhead import LayoutCE
                    if _trace:hits['layout_s']+=1
                    return LayoutCE.apply(x,layer.weight,y,int(os.environ.get('R50_TILE',1024)))
                if 'pad' in state['opts']:
                    from padhead import PadCE
                    if _trace:hits['pad']+=1
                    return PadCE.apply(x,layer.weight,y,int(os.environ.get('R50_TILE',1024)))
                if _trace:hits['pipe']+=1
                return ProjectCE.apply(x,layer.weight,y,int(os.environ.get('R50_TILE',1024)))
            if _trace:hits['pipe_fallback']+=1
        z=layer(x)
        return softcap(z.view(-1,z.size(-1)),y)
    ns['r50_head']=head
    ns['r50_eval14']=lambda: 'val14' in state['opts']
    def project20(y,w,scale):
        policies={16384:3,24576:3,32768:3,49152:3}
        if ('ar20' in state['opts'] and torch.is_grad_enabled() and y.requires_grad
            and y.size(1) in policies and y.shape==(1,y.size(1),768)
            and compatible(y) and compatible(w) and w.shape==(768,768)):
            if _trace:hits['ar20']+=1
            return y,w,scale,policies[y.size(1)]
        return ns['fused_scaled_linear'](y,w,scale)
    ns['r50_project20']=project20
    def gate_project(y,gate_input,gate_weight,heads,w,a):
        B,T=y.shape[:2]
        if ('gate39' in state['opts'] and torch.is_grad_enabled() and
               (T in (24576,32768,49152) or (T==16384 and 'gshort' in state['opts'])) and
               heads==6 and y.requires_grad and y.shape==(1,T,6,128) and
               gate_input.shape==(1,T,12) and gate_weight.shape==(6,12) and
               all(compatible(o) and o.device==y.device for o in (y,gate_input,w))
               and gate_weight.dtype==y.dtype and gate_weight.device==y.device and w.shape==(768,768)):
            if _trace:
                hits['avgate']+=1
                hits['ar20']+=1
                hits['gate39_'+str(T)]+=1
            # The autograd node below computes both the gate and projection.
            return y.view(1,T,768),w,a,3,gate_input,gate_weight
        t=ns['fused_gated_output'](y,gate_input,gate_weight,heads)
        return ns['r50_project20'](t.reshape(B,T,-1),w,a)
    ns['r50_gate39']=gate_project
    def qkv(x,w,scale):
        if 'gate' in state['opts'] and torch.is_grad_enabled() and x.requires_grad and (
            x.shape[0]==1 and x.shape[-1]==768 and w.shape==(2304,768) and compatible(x)):
            from gatepath import QKVSlice
            if _trace:hits['gate']+=1
            use_nz='qpack' in state['opts'] and x.shape[1]>=32768
            if _trace and use_nz:hits['qpack']+=1
            return QKVSlice.apply(x,w,scale,use_nz)
        return ns['fused_scaled_linear'](x,w,scale),x[...,:12]
    ns['r50_qkv']=qkv
    def prep(x,c,s,ve):
        if 'qrot' in state['opts'] and torch.is_grad_enabled() and x.requires_grad:
            from qrot import Prep,suitable
            if suitable(x,c,s,ve):
                if _trace:hits['qrot']+=1
                return Prep.apply(x,c,s,ve)
            if _trace:hits['qrot_fallback']+=1
        a,b,v=x.view(1,-1,18,128).chunk(3,dim=-2)
        q,k=norm(a),norm(b)
        rot=ns['rotary']
        return rot(q,c,s),rot(k,c,s),v if ve is None else v+ve.view_as(v)
    ns['r50_prep']=prep
    ref_res=ns['fused_residual_scale']
    def residual_scale(x,z,a,b):
        if 'res' in state['opts']:
            from residual import ResScale,suitable
            if suitable(x,z,a,b):
                if _trace:hits['res']+=1
                return ResScale.apply(x,z,a,b)
            if _trace:hits['res_fallback']+=1
        return ref_res(x,z,a,b)
    ns['fused_residual_scale']=residual_scale
    from av4front import install as install_avfront
    from av4gate import install as install_avgate
    install_avfront(ns,state,hits,_trace)
    from av4mixed import install as install_avmixed
    install_avmixed(ns,state,hits,_trace)
    install_avgate(ns,state,hits,_trace)
    from av4rr import install as install_avrr
    install_avrr(ns,state,hits,_trace)
    def start10(x,z,a,b,layer,attn,args):
        if 'joined10' in state['opts']:
            from joined10 import start
            return start(ns,hits,_trace,x,z,a,b,layer,attn,args,2 if 'joint38' in state['opts'] else int('sum12' in state['opts']))
        return ns['r50_start_res'](x,z,a,b,layer)
    ns['r50_start10']=start10
    from av4smear import install as install_avsmear
    install_avsmear(ns,state,hits,_trace)
    from av4embed import install as install_avembed
    from ml4full import install as install_mljoin
    install_avembed(ns,state,hits,_trace)
    from av4embrow import install as install_rows
    install_rows(ns,state,hits,_trace)
    install_mljoin(ns,state,hits,_trace)
    from av4embadam import install as install_adam
    install_adam(ns,state,hits,_trace)
    from fa4 import attention
    def selected_attention(*args,**kw):
        if 'fa4early' in state['opts']:
            from fa4_retire import attention as retire
            hint=24
            if 'fa27split' in state['opts'] and args[0].size(0)==49152:hint=16
            return retire(*args,hits=hits if _trace else None,pinned=('fastio' in state['opts']),policy=hint,**kw)
        if 'fa4ping' in state['opts']:
            from fa4_pipelined import attention as pipelined
            return pipelined(*args,hits=hits if _trace else None,**kw)
        if 'fa4tuned' in state['opts']:
            from fa4_tuned import attention as tuned
            return tuned(*args,hits=hits if _trace else None,**kw)
        if 'fa4pack' in state['opts']:
            from fa4_guard import attention as packed
            return packed(*args,hits=hits if _trace else None,**kw)
        if 'fa4fast' in state['opts']:
            from fa4_fast import attention as fast
            return fast(*args, hits=hits if _trace else None, **kw)
        if _trace and 'fa4' in state['opts']:hits['fa4_dispatch']+=1
        return attention('fa4' in state['opts'],*args,**kw)
    ns['r50_attn']=selected_attention
    def dw(g,x):
        if 'mlwave' in state['opts'] and (x.size(0)>=32768 or 'ml6' in state['opts']):
            if _trace and 'ml8' in state['opts'] and 'ml34' not in state['opts'] and x.size(0)==49152:hits['ml8_output']+=1
            if _trace:hits['outwave']+=1
            from ml4weight import weight_grad
            return weight_grad(g,x)
        return g.T@x
    ns['r50_dw']=dw
    if 'val25' in state['opts']:
        import val25
        val25.install(ns,state)
    if state['name'] in ('b3','brow'):
        from bchain import block
        def chain(x,z,w,fc,cp):
            if _trace:hits[state['name']]+=1
            return block(x,z,w,fc,cp,state['name'],'fastb' in state['opts'])
        ns['r50_bchain']=chain

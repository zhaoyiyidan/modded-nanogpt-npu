"""Fused Record 50 cautious-weight-decay DistAdam, rank-local update only."""
import ctypes as ct
import functools
import struct
import torch
from epilogues import symbol,compatible

@functools.lru_cache(None)
def _op():
    kernel=symbol('av4embadam',4,2)
    kernel.argtypes=kernel.argtypes+[ct.c_float]*7
    return kernel

def bf(x):
    # Only positive, normal hyperparameters enter this routine.
    bits=struct.unpack('<I',struct.pack('<f',x))[0]
    bits=(bits+0x7fff+((bits>>16)&1))&0xffff0000
    return struct.unpack('<f',struct.pack('<I',bits))[0]

@functools.lru_cache(2048)
def scalars(lr,t,wd,beta1,beta2,eps):
    step=lr*((1-beta2**t)**0.5/(1-beta1**t))
    return beta1,bf(1-beta1),beta2,bf(1-beta2),bf(eps),step,bf(lr*wd*lr)

def launch(p,m,v,g,lr,t,wd=.005,beta1=.65,beta2=.95,eps=1e-8,tile=3072):
    assert tile in (1536,3072) and p.numel()%tile==0
    _op()(torch.npu.current_stream().npu_stream,48,p.data_ptr(),m.data_ptr(),v.data_ptr(),g.data_ptr(),
          p.numel(),tile,*scalars(lr,t,wd,beta1,beta2,eps))
    # Match the original mul_()+add_(), mul_()+addcmul_() and add_().
    torch.autograd.graph.increment_version((m,m,v,v,p))

def install(ns,state,hits,trace):
    def step(p,m,v,g,lr,t,wd,beta1,beta2,eps,param):
        if ('avadam' not in state['opts'] or p.shape!=(25152,768) or torch.is_grad_enabled()
            or getattr(param,'wd_mul',1.0)!=1.0 or wd!=.005 or (beta1,beta2)!=(.65,.95)
            or eps!=1.e-8 or not all(x.shape==p.shape and compatible(x) for x in (p,m,v,g))):
            return False
        launch(p,m,v,g,lr,t,wd,beta1,beta2,eps,1536 if 'adam1536' in state['opts'] else 3072)
        if trace:hits['avadam']+=1
        return True
    ns['r50_adam']=step

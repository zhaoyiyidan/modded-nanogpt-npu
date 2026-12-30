"""Specializations for Record 50, batch dimension flat, BF16 storage only."""
from pathlib import Path
import os, ctypes as ct
import torch, torch_npu
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
def symbol(op,ptrargs,ints):
    variant=os.environ.get('R50_IMPL','default')
    assert variant in ('default','s2','s4'),variant
    suffix='_'+variant if op in ('mixed','dact','coda3') and variant!='default' else ''
    fn=getattr(ct.CDLL(str(ROOT/'build'/('lib'+op+suffix+'.so'))),op)
    fn.argtypes=[ct.c_void_p,ct.c_uint]+[ct.c_void_p]*ptrargs+[ct.c_uint]*ints
    fn.restype=None
    return fn
vt=symbol('vtail',3,2)
dc=symbol('direct',3,4)
def tail(x,g=None,mode=0,blocks=48):
    y=torch.empty_like(x)
    vt(torch.npu.current_stream().npu_stream,blocks,x.data_ptr(),g.data_ptr() if g is not None else None,
       y.data_ptr(),x.numel(),mode)
    return y
def proj(x,w,mode=3):
    y=x.new_empty((*x.shape[:-1],w.shape[0]))
    dc(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),y.data_ptr(),
       x.numel()//x.size(-1),w.shape[0],x.size(-1),mode)
    return y
def dense_storage(x):
    # A flat view of a gate that was produced as NCHW retains format 0
    # even after it has been reshaped to [T,768]. Plain ND and contiguous
    # NCHW have the same physical row-major order in these views.
    # Do not accept blocked storage such as NC1HWC0 or FRACTAL_NZ.
    fmt=torch_npu.get_npu_format(x)
    return fmt==2 or fmt==0
def compatible(x):
    return (x.device.type=='npu' and x.dtype==torch.bfloat16 and x.is_contiguous()
            and x.numel()>0 and x.numel()%16==0 and x.numel()<2**31 and x.data_ptr()%32==0
            and dense_storage(x) and x.device.index==torch.npu.current_device())
class Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        ctx.save_for_backward(x)
        return tail(x)
    @staticmethod
    def backward(ctx,dy):
        x,=ctx.saved_tensors
        g=dy.contiguous()
        if not compatible(g): return (x.relu()*g)*2
        return tail(x,g,1)
class Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        r=proj(x,w)
        ctx.save_for_backward(x,w,r)
        return r*r
    @staticmethod
    def backward(ctx,dy):
        x,w,r=ctx.saved_tensors
        dy=dy.contiguous()
        dr=tail(r,dy,3) if compatible(dy) else (r*dy)*2
        return dr@w,dr.view(-1,w.size(0)).T@x.reshape(-1,w.size(1))
mx=symbol('mixed',4,2)
def mix(x,w,variant=0):
    assert x.numel()% (128*768)==0 and w.shape==(3072,768)
    r=x.new_empty((*x.shape[:-1],3072))
    y=torch.empty_like(r)
    mx(torch.npu.current_stream().npu_stream,24,x.data_ptr(),w.data_ptr(),r.data_ptr(),y.data_ptr(),
       x.numel()//768,variant)
    return y,r
class Mixed(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w):
        y,r=mix(x,w)
        ctx.save_for_backward(x,w,r)
        return y
    @staticmethod
    def backward(ctx,dy):
        x,w,r=ctx.saved_tensors
        dy=dy.contiguous()
        dr=tail(r,dy,3) if compatible(dy) else (r*dy)*2
        return dr@w,dr.view(-1,w.size(0)).T@x.reshape(-1,w.size(1))
def install(ns,mode):
    ref=ns['relu_square']
    if 'vt' in mode.split('+'):
        def relu_square(x):
            if not compatible(x):return ref(x)
            return Activation.apply(x)
        ns['relu_square']=relu_square
    if {'cube','mix'} & set(mode.split('+')):
        def up(x,w):
            if not (x.size(-1)==768 and w.shape==(3072,768) and compatible(x) and compatible(w)):
                return ref(F.linear(x,w))
            if 'mix' in mode.split('+'):
                if x.numel()%(128*768):return Activation.apply(F.linear(x,w))
                return Mixed.apply(x,w)
            return Project.apply(x,w)
        ns['r50_up']=up

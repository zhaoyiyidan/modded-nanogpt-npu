"""Overlap gate derivatives with attention output dW. Preserve native dX."""
import torch
from av4gate import apply, op as gate_op
from ml4weight import weight_grad
from epilogues import symbol,compatible
from overlap import fork
op=symbol('gate39',10,2)
CHOICES=[[0,1,0],[0,3,0],[0,6,0],[1,6,0],[2,6,0],[3,6,0],[4,6,0],[5,6,0],[6,6,0],[7,6,0],[1,3,0],[3,3,0],[1,6,1],[3,6,1],[1,6,2],[3,6,2]]
def run(dt,y,g,dx,t,mode,stats=None):
    m=y.size(1)
    assert m in (16384,24576,32768,49152) and y.shape==dt.shape==(1,m,6,128)
    assert g.shape==(1,m,6) and dx.shape==t.shape==(1,m,768)
    assert all(compatible(q) and y.device==q.device for q in (dt,g,dx,t,y))
    assert -3<=mode<len(CHOICES)
    if mode<0:
        if mode==-1:
            dw=weight_grad(dx,t)
            return (*apply(dt,g,y,13),dw)
        gy,dg=torch.empty_like(y),torch.empty_like(g)
        ptrs=[q.data_ptr() for q in (dt,y,g,gy,dg)]
        main,side=fork(y.device)
        side.wait_stream(main)
        if mode==-2:
            gate_op(side.npu_stream,48,*ptrs,m,13)
            dw=weight_grad(dx,t)
        else:
            dw=weight_grad(dx,t)
            gate_op(side.npu_stream,48,*ptrs,m,13)
        main.wait_stream(side)
        return gy,dg,dw
    assert m!=16384
    if stats is not None:
        assert stats.shape==(48,16) and stats.dtype==torch.int64 and stats.device==y.device and stats.is_contiguous()
    tmp=dx.new_empty((25,768,768),dtype=torch.float32)
    dw=dx.new_empty((768,768))
    gy,dg=torch.empty_like(y),torch.empty_like(g)
    op(torch.npu.current_stream().npu_stream,24,*[q.data_ptr() for q in (dx,t,tmp,dw,dt,y,g,gy,dg)],
       None if stats is None else stats.data_ptr(),m,mode)
    return gy,dg,dw

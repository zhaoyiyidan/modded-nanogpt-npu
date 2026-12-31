"""Exact softcap CE for the Record 50 training call site. Evaluation is unchanged."""
from epilogues import symbol
import torch,torch_npu,os
ce=symbol('ce',6,2)
def usable(x,y):
    return (x.ndim==2 and x.shape[1]==50304 and 48<=x.size(0)<=49152 and x.dtype==torch.bfloat16
        and y.shape==(x.size(0),) and y.dtype==torch.int64 and x.device==y.device and x.device.type=='npu'
        and x.device.index==torch.npu.current_device() and x.is_contiguous() and y.is_contiguous()
        and torch_npu.get_npu_format(x)==2 and x.data_ptr()%32==0)
def forward(x,y,mode=0):
    assert usable(x,y) and mode in (0,1)
    loss=x.new_empty(())
    s=x.new_empty((x.size(0),),dtype=torch.float32)
    tmp=x.new_empty((48,),dtype=torch.float32)
    ce(torch.npu.current_stream().npu_stream,48,x.data_ptr(),y.data_ptr(),s.data_ptr(),tmp.data_ptr(),loss.data_ptr(),None,x.size(0),mode)
    return loss,s
def backward(g,x,y,s,mode=2):
    assert g.numel()==1 and g.dtype==x.dtype and g.device==x.device and mode in (2,3)
    assert usable(x,y) and s.shape==y.shape and s.dtype==torch.float32 and s.device==x.device and s.is_contiguous()
    dx=torch.empty_like(x)
    ce(torch.npu.current_stream().npu_stream,48,x.data_ptr(),y.data_ptr(),s.data_ptr(),None,g.data_ptr(),dx.data_ptr(),x.size(0),mode)
    return dx
class SmallCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,y):
        loss,s=forward(x,y,int(os.environ.get('R50_CEF','0')))
        ctx.save_for_backward(x,y,s)
        return loss
    @staticmethod
    def backward(ctx,g):
        x,y,s=ctx.saved_tensors
        return backward(g.contiguous(),x,y,s,int(os.environ.get('R50_CEB','2'))),None

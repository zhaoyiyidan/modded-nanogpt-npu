from epilogues import symbol,compatible
import torch
op=symbol('resid',9,2)
def suitable(x,z,a,b):
    return (x.ndim==3 and x.shape==z.shape and x.numel()%8192==0 and compatible(x) and compatible(z)
           and a.numel()==b.numel()==1 and x.dtype==a.dtype==b.dtype and a.device==b.device==x.device)
class ResScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,z,a,b):
        assert suitable(x,z,a,b)
        y=torch.empty_like(x)
        op(torch.npu.current_stream().npu_stream,48,x.data_ptr(),z.data_ptr(),a.data_ptr(),b.data_ptr(),
           None,y.data_ptr(),None,None,None,x.numel(),0)
        ctx.save_for_backward(x,z,a,b)
        return y
    @staticmethod
    def backward(ctx,g):
        x,z,a,b=ctx.saved_tensors
        g=g.contiguous()
        if compatible(g):
            y,d,pa,pb=[torch.empty_like(g) for _ in range(4)]
            op(torch.npu.current_stream().npu_stream,48,x.data_ptr(),z.data_ptr(),a.data_ptr(),b.data_ptr(),
               g.data_ptr(),y.data_ptr(),d.data_ptr(),pa.data_ptr(),pb.data_ptr(),x.numel(),1)
        else:y,d,pa,pb=g*a,g*b,g*x,g*z
        return y,d,pa.sum((0,1,2)).reshape_as(a),pb.sum((0,1,2)).reshape_as(b)

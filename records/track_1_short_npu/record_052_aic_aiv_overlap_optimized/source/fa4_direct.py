"""Record 50 BF16 TND backward with one owner per document/head."""
import heapq,struct
import numpy as np
import torch,torch_npu
from epilogues import symbol

_mm=symbol('fa4mm',5,5)
_core=symbol('fa4bwd',11,4)
def bits(scale):return struct.unpack('I',struct.pack('f',scale))[0]
def jobs(lengths,w,rotate=True):
    # Distribute whole document-head pairs to 24 AICs. Each owner follows
    # the original 48-way contribution order. No inter-core atomics.
    tasks=[]
    pos=off=0
    assert w%128==0 and 128<=w<=2048
    for n in lengths:
        assert 1<=n<=2048
        count=(n+127)//128
        work=sum(min(r+1,w//128+1) for r in range(count))
        blocks=sum(min(count-j,4+w//128) for j in range(0,count,4))
        for head in range(6):
            tasks.append((work,pos*6+head,pos*6+n*head,n,off,blocks))
            off+=blocks
        pos+=n
    stride=(off+47)//48
    rotate=rotate and pos in (16384,32768,49152) and stride>=(16 if w<=384 else 25)
    q=[(0,i) for i in range(24)]
    lanes=[[] for _ in q]
    for cost,addr,stat,n,off,blocks in sorted(tasks,key=lambda x:-x[0]):
        total,i=heapq.heappop(q)
        cut=stride-off%stride
        rot=(stride<<16)|cut if rotate and cut<blocks else 0
        lanes[i].append((addr,stat,n,rot))
        heapq.heappush(q,(total+cost,i))
    width=1+max(map(len,lanes))
    plan=np.zeros((24,width,4),dtype=np.int32)
    for i,lane in enumerate(lanes):
        plan[i,0,0]=len(lane)
        if lane:plan[i,1:1+len(lane)]=lane
    return plan
_mask={}
def prepare(lengths,w,device):
    if device not in _mask:
        t=torch.arange(128,device=device)
        _mask[device]=(t[:,None]<t[None,:]).float()*(-1.e25)
    return torch.from_numpy(jobs(lengths,w)).to(device,non_blocking=True),_mask[device]
def _plain(a):
    return a.is_contiguous() and a.device.type=='npu' and torch_npu.get_npu_format(a) in (0,2)
def pre(y,dy):
    out=y.new_empty((*y.shape[:2],8),dtype=torch.float32)
    _mm(torch.npu.current_stream().npu_stream,48,y.data_ptr(),dy.data_ptr(),out.data_ptr(),None,None,
        y.numel()//128,0,0,0,3)
    return out
def post(g,scale):
    size=g.numel()//3
    out=g.new_empty(g.shape,dtype=torch.bfloat16)
    stream=torch.npu.current_stream().npu_stream
    for i in range(3):
        _mm(stream,48,g.data_ptr()+4*size*i,out.data_ptr()+2*size*i,None,None,None,
            size,0,0,bits(1. if i==2 else scale),6)
    return tuple(out.unbind(0))
def inner(q,k,v,dy,mx,ss,dt,mask,plan,scale,w):
    m=q.size(0)
    work=q.new_empty((24,2,3,128,128),dtype=torch.float32)
    g=q.new_empty((3,m,6,128),dtype=torch.float32)
    _core(torch.npu.current_stream().npu_stream,24,
        *[z.data_ptr() for z in (q,k,v,dy,work,g,mx,ss,dt,mask,plan)],m,plan.size(1),w,bits(scale))
    return g
def backward(q,k,v,dy,mx,ss,y,mask,plan,scale,w):
    m=q.size(0)
    assert m%32==0 and 0<m<=49152
    assert all(z.shape==(m,6,128) and z.dtype==torch.bfloat16 for z in (q,k,v,dy,y))
    assert mx.shape==ss.shape==(m,6,8) and mx.dtype==ss.dtype==mask.dtype==torch.float32
    assert plan.shape[0]==24 and plan.shape[-1]==4 and plan.dtype==torch.int32
    assert mask.shape==(128,128) and all(_plain(z) and z.device==q.device for z in (q,k,v,dy,y,mx,ss,mask,plan))
    dt=pre(y,dy)
    g=inner(q,k,v,dy,mx,ss,dt,mask,plan,scale,w)
    return post(g,scale)

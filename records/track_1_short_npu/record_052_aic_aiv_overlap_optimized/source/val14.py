"""Evaluation head in the canonical order with delayed scalar transfers.
Keep the 4096-token chunking, FP32 cross entropy and serial Python sums.
"""
import torch,torch_npu
import torch.nn.functional as F
from epilogues import symbol
_cap=None
V=50304
CH=4096
_tables={}
_streams={}

def codes(dev):
    return torch.arange(65536,dtype=torch.int32).short().view(torch.bfloat16).to(dev)

def table(x,fn):
    if x.device not in _tables:
        q=codes(x.device)
        z=q.repeat(CH*V//q.numel()).view(CH,V)
        val=fn(z,z.new_tensor(.13333333333333333),z.new_tensor(30.))
        assert val.is_contiguous() and val.dtype==q.dtype
        _tables[x.device]=val.flatten()[:65536].clone()
    return _tables[x.device]

def cap(logits,tab,mode):
    global _cap
    if _cap is None:_cap=symbol('cap14',3,2)
    assert mode in range(8) and logits.dtype==tab.dtype==torch.bfloat16
    assert tab.shape==(65536,) and tab.is_contiguous() and tab.device==logits.device
    assert logits.is_contiguous() and torch_npu.get_npu_format(logits)==2 and logits.numel()%4096==0
    out=torch.empty_like(logits,dtype=torch.float32)
    _cap(torch.npu.current_stream().npu_stream,48,logits.data_ptr(),tab.data_ptr(),out.data_ptr(),logits.numel(),mode)
    return out

def evaluate(x,w,target,fn,mode,overlap=False,report=False):
    assert not torch.is_grad_enabled() and mode in range(-2,8)
    assert x.ndim==2 and x.size(1)==768 and w.shape==(V,768)
    n=x.size(0)
    assert n%CH==0 and x.dtype==w.dtype==torch.bfloat16 and x.device==w.device==target.device
    assert target.shape==(n,) and target.dtype==torch.int64
    main=torch.npu.current_stream()
    if mode>=0:tab=table(x,fn)
    elif mode==-1:scale,limit=x.new_tensor(.13333333333333333),x.new_tensor(30.)
    if overlap:
        if x.device not in _streams:_streams[x.device]=torch.npu.Stream()
        side=_streams[x.device]
        side.wait_stream(main)
    else:side=main
    results=[]
    pending=[None,None]
    for start in range(0,n,CH):
        i=start//CH
        if overlap and i>=2:main.wait_event(pending[i%2][1])
        z=F.linear(x[start:start+CH],w)
        if overlap:side.wait_stream(main)
        with torch.npu.stream(side):
            if mode==-2:
                logits=fn(z,z.new_tensor(.13333333333333333),z.new_tensor(30.)).float()
            elif mode==-1:
                logits=fn(z,scale,limit).float()
            else:
                logits=cap(z,tab,mode)
            score=F.cross_entropy(logits,target[start:start+CH],reduction="sum")
            results.append(score.item() if mode==-2 else score)
            del logits
            if overlap:
                # Hold the projection until the reader has finished.
                pending[i%2]=(z,side.record_event())
    if overlap:main.wait_stream(side)
    if mode!=-2:results=torch.stack(results).cpu().tolist()
    if report:return results
    total=0.
    for loss in results:total+=loss
    return torch.tensor(total/n,device=x.device,dtype=torch.float32)

def validate(x,w,target,fn,mode,overlap):
    # The normal path uses the original FP32 CE and summation order.
    # The extra diagnostic also compares *unreduced* losses. On this
    # CANN build even two consecutive native sums need not agree bitwise.
    import os
    if os.environ.get('R50_VALPAIR')!='1':
        return evaluate(x,w,target,fn,mode,overlap)
    import json,torch.distributed as dist
    ref=evaluate(x,w,target,fn,-2,False,True)
    tested=evaluate(x,w,target,fn,mode,overlap,True)
    assert len(ref)==len(tested)==64 and mode>=0
    ops=table(x,fn)
    all_rows=[]
    for i in range(64):
        r=slice(i*CH,(i+1)*CH)
        raw=F.linear(x[r],w)
        orig=fn(raw,raw.new_tensor(.13333333333333333),raw.new_tensor(30.)).float()
        direct=cap(raw,ops,mode)
        co=F.cross_entropy(orig,target[r],reduction='none')
        cd=F.cross_entropy(direct,target[r],reduction='none')
        bad_cap=(orig.view(torch.int32)!=direct.view(torch.int32)).int().sum()
        bad_loss=(co.view(torch.int32)!=cd.view(torch.int32)).int().sum()
        repeat=F.cross_entropy(orig,target[r],reduction='sum')
        all_rows.append((bad_cap,bad_loss,repeat))
        del orig,direct,raw,co,cd
    cap_bad,loss_bad,repeats=[torch.stack(v).cpu().tolist() for v in zip(*all_rows)]
    rec=dict(rank=dist.get_rank(),chunks=len(ref),original=ref,trial=tested,repeat=repeats,
             cap_bad=sum(cap_bad),loss_bad=sum(loss_bad),tokens=x.size(0),vocab=V)
    with open('valpair_'+str(rec['rank'])+'.jsonl','a') as file:
        file.write(json.dumps(rec)+'\n')
    assert rec['cap_bad']==rec['loss_bad']==0
    acc=0.
    for loss in tested:acc+=loss
    return torch.tensor(acc/x.size(0),device=x.device,dtype=torch.float32)

"""Construct the packed backward plan in groups of six identical-cost heads.

All 24 AICs start at zero load. A stable, least-loaded assignment of one
document's six heads preserves equal load within groups of six by induction.
Emit the 24-lane plan with the same offsets and CANN rotation as fa4_direct.
"""
import heapq
import numpy as np

_HEADS=np.arange(6,dtype=np.int32)[None,:,None]
_COSTS={w*128:[(sum(min(r+1,w+1) for r in range(c)),
                 sum(min(c-j,4+w) for j in range(0,c,4)))
                for c in range(17)] for w in range(1,17)}

def jobs(lengths,w):
    costs=_COSTS[w]
    tasks=[]
    pos=off=0
    for n in lengths:
        assert 1<=n<=2048
        cost,blocks=costs[(n+127)//128]
        tasks.append((-cost,pos,n,off,blocks))
        pos+=6*n
        off+=6*blocks
    stride=(off+47)//48
    heap=[(0,i) for i in range(4)]
    lanes=[[] for _ in heap]
    for item in sorted(tasks):
        total,i=heap[0]
        lanes[i].append(item[1:])
        heapq.heapreplace(heap,(total-item[0],i))
    width=1+max(map(len,lanes))
    info=np.zeros((4,1,width-1,4),dtype=np.int32)
    plan=np.zeros((4,6,width,4),dtype=np.int32)
    for i,lane in enumerate(lanes):
        plan[i,:,0,0]=len(lane)
        if lane:info[i,0,:len(lane),:]=lane
    pos,n,off,blocks=np.moveaxis(info,-1,0)
    dest=plan[:,:,1:]
    dest[...,0]=pos+_HEADS*(n>0)
    dest[...,1]=pos+n*_HEADS
    dest[...,2]=n
    cut=stride-(off+blocks*_HEADS)%stride
    dest[...,3]=np.where(cut<blocks,(stride<<16)|cut,0)
    return plan.reshape(24,width,4)




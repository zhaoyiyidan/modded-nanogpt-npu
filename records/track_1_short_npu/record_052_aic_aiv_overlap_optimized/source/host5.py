"""Host staging for the original FineWeb document spans and FA schedules."""
import torch,numpy as np
from functools import lru_cache

def stage(t):
    # Each CPU allocation keeps PyTorch's stream tracking. Never overwrite
    # an input that is still in transit to the NPU.
    return t.pin_memory()

def packed(tokens,starts,ends):
    assert tokens.device.type=='cpu' and tokens.dtype==torch.uint16
    source=tokens.numpy()
    return torch.from_numpy(np.concatenate([source[i:j] for i,j in zip(starts,ends)]))

@lru_cache(maxsize=2)
def schedule(cuts,window,device,stream,mask_size):
    from fa4_tuned import triangle,jobs
    if not cuts or cuts[-1]>=1024*len(cuts):return None
    lengths=[b-a for a,b in zip((0,*cuts[:-1]),cuts)]
    if min(lengths)<1 or max(lengths)!=mask_size or len(set(lengths))<2:return None
    cpu=stage(torch.from_numpy(jobs(lengths,window)))
    return cpu.to(device,non_blocking=True),triangle(device,stream)

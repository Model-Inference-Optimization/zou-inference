"""Exact passed V2 JIT body, extended host width only behind a new GPU gate."""
from hashlib import sha256
import importlib.util
from pathlib import Path

from decode_contracts import PRIMITIVE,KERNEL_SHA,MAX_WIDTH,require


def load(parent=PRIMITIVE):
    p=Path(parent)/'kernel.py'
    require(sha256(p.read_bytes()).hexdigest()==KERNEL_SHA,'Exact V2 primitive body required')
    spec=importlib.util.spec_from_file_location('_stable_decode_parent_kernel',p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def repair(kernel,logits,starts,ends,output,status):
    import torch
    from vllm.triton_utils import triton
    n,width=logits.shape
    require(logits.is_cuda and logits.dtype==torch.float32 and 1<=width<=MAX_WIDTH and logits.stride(1)==1,'Bounded real FP32 C4 logits view')
    require(output.dtype==torch.int32 and output.shape==(n,512)and output.is_contiguous(),'Original contiguous512 output')
    require(status.dtype==torch.int32 and status.shape==(n,4)and status.is_contiguous(),'Preallocated native rowsx4 status')
    require(starts.dtype==ends.dtype==torch.int32 and starts.shape==ends.shape==(n,),'Actual zero-start/row-end tensors')
    require(all(t.device==logits.device for t in(starts,ends,output,status)),'Same device')
    if n:
        # <=65536 dispatches the original passed public wrapper unchanged.
        if width<=65536:return kernel.repair(logits,starts,ends,output,status)
        # 81920 ->BLOCK131072 is NOT assumed qualified by the older gate.
        # This exact unmodified JIT body requires the separate gate.py receipt.
        kernel._repair[(n,)](logits,starts,ends,output,status,width,logits.stride(0),1,
            triton.next_power_of_2(width),num_warps=8)
    return output

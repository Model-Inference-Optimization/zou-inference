"""Opt-in byte-exact FP8 AG packet candidate; import does not load CUDA.

This changes only dispatch transport: Q, UE8M0 scales, route weights and IDs
share one byte packet. It retains BF16 reduce-scatter and the async bridge's
ready/done protocol. No GPU performance/correctness claim is made here.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import wraps
from hashlib import sha256
from pathlib import Path
import os

EXPECTED = {
 "all2all.py":"6742f0a423c98cdef2e73b808d84c6773271f4738a6ebab356dd21b2f241b5dc",
 "cuda_communicator.py":"b129b6a99e9382dc472c96e9497f4e3e12c346fc115af7abb12bbeda0b7f60f3",
 "pynccl.py":"2e63b5e2f08e52d495323ee96b624cce0f94362c175bf3cb0f33efde01b65991",
}

def align(value, multiple=16):
    return (value+multiple-1)//multiple*multiple

@dataclass(frozen=True)
class Layout:
    widths: tuple[int,int,int,int]
    offsets: tuple[int,int,int,int]
    row_bytes: int

    @classmethod
    def make(cls, hidden, topk, id_bytes):
        if type(hidden) is not int or hidden < 32 or hidden % 32:
            raise ValueError("K32 FP8 payload required")
        if type(topk) is not int or topk < 1 or id_bytes not in (4,8):
            raise ValueError("Positive topk and int32/int64 expert IDs required")
        # Order on the wire: payload, scales, float32 route weights, expert IDs.
        widths=(hidden,hidden//32,topk*4,topk*id_bytes)
        offsets=[]; end=0
        for width in widths:
            offsets.append(align(end));end=offsets[-1]+width
        return cls(widths,tuple(offsets),align(end))

def pack_reference(fields, layout):
    """CPU byte reference for tests, not the runtime transport."""
    rows=len(fields[0])
    if len(fields)!=4 or any(len(x)!=rows for x in fields):
        raise ValueError("Four row-aligned fields required")
    result=[]
    for row in range(rows):
        packet=bytearray(layout.row_bytes)
        for values,width,offset in zip(fields,layout.widths,layout.offsets):
            value=values[row]
            if len(value)!=width:raise ValueError("Field width mismatch")
            packet[offset:offset+width]=value
        result.append(bytes(packet))
    return result

def unpack_reference(packets,layout):
    if any(len(row)!=layout.row_bytes for row in packets):
        raise ValueError("Packet width mismatch")
    return [[row[start:start+width] for row in packets]
            for start,width in zip(layout.offsets,layout.widths)]

def eligible(q,weights,ids,extras,torch):
    if extras is None or len(extras)!=1:
        return False
    scale=extras[0]
    if any(x.ndim!=2 or not x.is_contiguous() for x in (q,weights,ids,scale)):
        return False
    if q.dtype!=torch.uint8 or scale.dtype!=torch.uint8 or weights.dtype!=torch.float32:
        return False
    if ids.dtype not in (torch.int32,torch.int64) or q.shape[1]%32:
        return False
    if any(x.device!=q.device or x.shape[0]!=q.shape[0] for x in (weights,ids,scale)):
        return False
    return (scale.shape[1]==q.shape[1]//32 and weights.shape==ids.shape and
            q.device.type=="cuda" and q.shape[1]>0 and weights.shape[1]>0)

def make_dispatch(original,torch,codec):
    @wraps(original)
    def dispatch(self,hidden_states,topk_weights,topk_ids,is_sequence_parallel=False,extra_tensors=None):
        args=(hidden_states,topk_weights,topk_ids)
        if torch.cuda.is_current_stream_capturing() or not eligible(*args,extra_tensors,torch):
            return original(self,*args,is_sequence_parallel=is_sequence_parallel,extra_tensors=extra_tensors)
        group=self._get_comm_group(is_sequence_parallel)
        sizes=self._get_sizes(hidden_states.shape[0],group)
        if len(sizes)!=group.world_size or sizes[group.rank_in_group]!=hidden_states.shape[0]:
            raise ValueError("Packed AG sizes differ from lane DPMetadata")
        layout=Layout.make(hidden_states.shape[1],topk_weights.shape[1],topk_ids.element_size())
        fields=(hidden_states,extra_tensors[0],topk_weights,topk_ids)
        packet=codec.pack(fields,layout)
        # Tensor, deliberately not list[Tensor]: exactly one native all_gatherv.
        gathered=group.all_gatherv(packet,dim=0,sizes=sizes)
        q,scale,weights,ids=codec.unpack(gathered,layout,fields)
        return q,weights,ids,[scale]
    dispatch._task3_packed_fp8_ag=True
    return dispatch

def install():
    if os.environ.get("TASK3_PACKED_FP8_AG")!="1":
        raise RuntimeError("Explicit TASK3_PACKED_FP8_AG=1 required in a new worker")
    import torch
    from vllm.distributed.device_communicators import all2all
    from .triton_codec import TritonCodec
    root=Path(all2all.__file__).resolve().parent
    for name,expected in EXPECTED.items():
        if sha256((root/name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError(f"Communication source changed: {name}")
    cls=all2all.AgRsAll2AllManager
    if getattr(cls.dispatch,"_task3_packed_fp8_ag",False):
        return {"installed":True,"already_installed":True}
    if cls.dispatch.__module__!=all2all.__name__:
        raise RuntimeError("Unexpected existing dispatch overlay")
    cls.dispatch=make_dispatch(cls.dispatch,torch,TritonCodec())
    return {"installed":True,"capture":"native fallback","gpu_qualified":False,
            "transport":"one lossless byte-packet AG; BF16 RS unchanged",
            "per_lane_calls":"uniform: 4 AG -> 1 AG; nonuniform DP4: 16 broadcasts -> 4 broadcasts",
            "overhead":"one pack and one unpack GPU kernel; aligned wire padding"}

"""C4 physical-index mapping with invalid-token masking fused into the map.
For real tokens this matches vLLM compute_global_topk_indices_and_lens.
For padding tokens, indices are also -1 (native writes only length zero).
"""
import torch
from vllm.triton_utils import triton, tl

@triton.jit
def _map_kernel(LOCAL, OUT, LENS, REQ, TABLE, VALID,
                IN_STRIDE:tl.constexpr, OUT_STRIDE:tl.constexpr,
                TABLE_STRIDE:tl.constexpr, PAGE:tl.constexpr,
                WIDTH:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(0)
    offsets=tl.arange(0,BLOCK)
    local=tl.load(LOCAL+row*IN_STRIDE+offsets,offsets<WIDTH,other=-1)
    row_valid=tl.load(VALID+row)
    valid=(offsets<WIDTH)&(local>=0)&row_valid
    req=tl.load(REQ+row)
    block=tl.load(TABLE+req*TABLE_STRIDE+local//PAGE,mask=valid,other=0)
    physical=block*PAGE+local%PAGE
    tl.store(OUT+row*OUT_STRIDE+offsets,tl.where(valid,physical,-1),offsets<WIDTH)
    tl.store(LENS+row,tl.sum(valid.to(tl.int32),0))

def compute_global_topk_indices_and_lens(topk_indices, token_to_req_indices,
        block_table, block_size, is_valid_token):
    out=torch.empty_like(topk_indices)
    lens=torch.empty(topk_indices.shape[0],device=topk_indices.device,dtype=torch.int32)
    width=topk_indices.shape[-1]
    _map_kernel[(topk_indices.shape[0],)](topk_indices,out,lens,token_to_req_indices,
        block_table,is_valid_token,topk_indices.stride(0),out.stride(0),
        block_table.stride(0),int(block_size),width,triton.next_power_of_2(width),
        num_warps=4)
    return out,lens

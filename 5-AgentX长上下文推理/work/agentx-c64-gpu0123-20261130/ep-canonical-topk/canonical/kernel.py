"""In-place ascending selected logical IDs, original -1 padding last."""
import torch
from vllm.triton_utils import triton, tl


@triton.jit
def _sort512(output, stride0: tl.constexpr, rows: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, 512)
    if row < rows:
        ids = tl.load(output + row * stride0 + cols)
        keys = tl.where(ids == -1, 2147483647, ids)
        ordered = tl.sort(keys, descending=False)
        result = tl.where(ordered == 2147483647, -1, ordered)
        tl.store(output + row * stride0 + cols, result)


def sort512(output):
    if output.dtype != torch.int32 or output.ndim != 2 or output.shape[1] != 512 or output.stride(1) != 1 or output.stride(0) < 512:
        raise RuntimeError('Exact int32 original topk512 destination required')
    if output.shape[0]:
        _sort512[(output.shape[0],)](output, output.stride(0), output.shape[0], num_warps=4)
    return output

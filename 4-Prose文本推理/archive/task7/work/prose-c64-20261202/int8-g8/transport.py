"""Per-row scaled FP8 TP SUM; separate component qualification is required."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def row_max(X, S, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * H + col, col < H, 0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    tl.store(S + row, tl.maximum(maximum, 1.0e-12))


@triton.jit
def encode(X, S, Q, N: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + pos, pos < N, 0).to(tl.float32)
    maximum = tl.load(S + pos // H, pos < N, 1)
    # Four ranks each contribute at most magnitude 64, below e4m3's 448.
    tl.store(Q + pos, x * (64.0 / maximum), pos < N)


@triton.jit
def decode(Q, S, Y, N: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    q = tl.load(Q + pos, pos < N, 0.0).to(tl.float32)
    maximum = tl.load(S + pos // H, pos < N, 1)
    tl.store(Y + pos, q * (maximum / 64.0), pos < N)


def all_reduce(x, communicator):
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError('FP8 transport requires contiguous 2D BF16 activations')
    rows, hidden = x.shape
    scales = torch.empty(rows, device=x.device, dtype=torch.float32)
    row_max[(rows,)](x, scales, hidden, triton.next_power_of_2(hidden))
    global_scales = communicator.all_reduce(scales, op=dist.ReduceOp.MAX)
    encoded = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    encode[(triton.cdiv(x.numel(), 1024),)](
        x, global_scales, encoded, x.numel(), hidden, 1024)
    summed = communicator.all_reduce(encoded)
    output = torch.empty_like(x)
    decode[(triton.cdiv(x.numel(), 1024),)](
        summed, global_scales, output, x.numel(), hidden, 1024)
    return output


@triton.jit
def decode_gathered(Q, S, Y, N: tl.constexpr, H: tl.constexpr,
                    ROWS: tl.constexpr, B: tl.constexpr):
    pos = tl.program_id(0) * B + tl.arange(0, B)
    total = tl.full((B,), 0, tl.float32)
    for rank in tl.static_range(4):
        q = tl.load(Q + rank * N + pos, pos < N, 0.0).to(tl.float32)
        maximum = tl.load(S + rank * ROWS + pos // H, pos < N, 1)
        total += q * (maximum / 64.0)
    tl.store(Y + pos, total, pos < N)


def all_gather_reduce(x, communicator):
    """Quantize once, gather bytes, then accumulate all four ranks in FP32."""
    if x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError('FP8 gather requires contiguous 2D BF16 activations')
    rows, hidden = x.shape
    scales = torch.empty(rows, device=x.device, dtype=torch.float32)
    row_max[(rows,)](x, scales, hidden, triton.next_power_of_2(hidden))
    encoded = torch.empty(x.shape, device=x.device, dtype=torch.float8_e4m3fn)
    encode[(triton.cdiv(x.numel(),1024),)](x,scales,encoded,x.numel(),hidden,1024)
    all_scales = torch.empty(rows * 4, device=x.device, dtype=torch.float32)
    gathered = torch.empty((rows * 4,hidden),device=x.device,dtype=encoded.dtype)
    communicator.all_gather(all_scales, scales)
    communicator.all_gather(gathered, encoded)
    output = torch.empty_like(x)
    decode_gathered[(triton.cdiv(x.numel(),1024),)](
        gathered,all_scales,output,x.numel(),hidden,rows,1024)
    return output

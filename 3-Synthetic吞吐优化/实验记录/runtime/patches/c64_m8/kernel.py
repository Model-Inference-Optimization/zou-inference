"""One warp computes W[16,K] @ X[8,K].T with native MX FP4/FP8 bytes."""
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32, Float32
from b12x._lib.intrinsics import e2m1x8_to_qmma_e2m1x8, mxfp8_mma_m16n8k32_f32_e2m1
from .intrinsic import mma_weight_fp4_activation_fp8


@cute.jit
def weight_four(packed: cute.Tensor, row: Int32, k: Int32):
    """Lossless nibble->center-four-bit E2M1 byte containers."""
    word = Uint32(packed[row, k // Int32(8)])
    lo, hi = e2m1x8_to_qmma_e2m1x8(word)
    result = lo
    if (k & Int32(4)) != Int32(0):
        result = hi
    return result


@cute.jit
def activation_four(raw: cute.Tensor, token: Int32, k: Int32, valid: Int32):
    word = Uint32(0)
    if token < valid:
        for i in cutlass.range_constexpr(4):
            word = word | (Uint32(raw[token, k + Int32(i)]) << Uint32(8 * i))
    return word


class TransposeProbe:
    def __init__(self, k):
        if k not in (32, 64, 128):
            raise ValueError("probe supports K32/64/128")
        self.k = int(k)

    @cute.jit
    def __call__(self, weights: cute.Tensor, activations: cute.Tensor,
                 weight_scales: cute.Tensor, activation_scales: cute.Tensor,
                 output: cute.Tensor, valid: Int32, stream: cuda.CUstream):
        self.kernel(weights, activations, weight_scales, activation_scales,
                    output, valid).launch(grid=(1, 1, 1), block=(32, 1, 1),
                                          stream=stream)

    @cute.kernel
    def kernel(self, weights: cute.Tensor, activations: cute.Tensor,
               weight_scales: cute.Tensor, activation_scales: cute.Tensor,
               output: cute.Tensor, valid: Int32):
        lane, _, _ = cute.arch.thread_idx()
        g = Int32(lane) >> Int32(2)
        c = Int32(lane) & Int32(3)
        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)
        for kb in cutlass.range_constexpr(self.k // 32):
            start = Int32(kb * 32) + c * Int32(4)
            a0 = weight_four(weights, g, start)
            a1 = weight_four(weights, g + Int32(8), start)
            a2 = weight_four(weights, g, start + Int32(16))
            a3 = weight_four(weights, g + Int32(8), start + Int32(16))
            b0 = activation_four(activations, g, start, valid)
            b1 = activation_four(activations, g, start + Int32(16), valid)
            sfa = Uint32(0)
            if c < Int32(2):
                sfa = Uint32(weight_scales[g + c * Int32(8), Int32(kb)])
            sfb = Uint32(127)
            if c == Int32(0):
                if g < valid:
                    sfb = Uint32(activation_scales[g, Int32(kb)])
            d0, d1, d2, d3 = mma_weight_fp4_activation_fp8(
                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb)
        token0 = c * Int32(2)
        if token0 < valid:
            output[g, token0] = d0
            output[g + Int32(8), token0] = d2
        if token0 + Int32(1) < valid:
            output[g, token0 + Int32(1)] = d1
            output[g + Int32(8), token0 + Int32(1)] = d3


class NativeOrientationProbe(TransposeProbe):
    """Control: unchanged installed E4M3 A / E2M1 B helper, 2 output tiles."""
    @cute.jit
    def __call__(self, weights: cute.Tensor, activations: cute.Tensor,
                 weight_scales: cute.Tensor, activation_scales: cute.Tensor,
                 output: cute.Tensor, valid: Int32, stream: cuda.CUstream):
        self.kernel(weights, activations, weight_scales, activation_scales,
                    output, valid).launch(grid=(2, 1, 1), block=(32, 1, 1),
                                          stream=stream)

    @cute.kernel
    def kernel(self, weights: cute.Tensor, activations: cute.Tensor,
               weight_scales: cute.Tensor, activation_scales: cute.Tensor,
               output: cute.Tensor, valid: Int32):
        lane, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        g = Int32(lane) >> Int32(2)
        c = Int32(lane) & Int32(3)
        row = Int32(block) * Int32(8) + g
        d0 = Float32(0.0)
        d1 = Float32(0.0)
        d2 = Float32(0.0)
        d3 = Float32(0.0)
        for kb in cutlass.range_constexpr(self.k // 32):
            start = Int32(kb * 32) + c * Int32(4)
            a0 = activation_four(activations, g, start, valid)
            a1 = activation_four(activations, g + Int32(8), start, valid)
            a2 = activation_four(activations, g, start + Int32(16), valid)
            a3 = activation_four(activations, g + Int32(8), start + Int32(16), valid)
            b0 = weight_four(weights, row, start)
            b1 = weight_four(weights, row, start + Int32(16))
            sfa = Uint32(127)
            token = g + c * Int32(8)
            if c < Int32(2):
                if token < valid:
                    sfa = Uint32(activation_scales[token, Int32(kb)])
            sfb = Uint32(0)
            if c == Int32(0):
                sfb = Uint32(weight_scales[row, Int32(kb)])
            d0, d1, d2, d3 = mxfp8_mma_m16n8k32_f32_e2m1(
                d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb)
        col0 = Int32(block) * Int32(8) + c * Int32(2)
        if g < valid:
            output[col0, g] = d0
            output[col0 + Int32(1), g] = d1

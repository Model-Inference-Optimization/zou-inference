"""Warp-contiguous FC1 epilogue; BF16 rounding and native MXFP8 scale math."""
from __future__ import annotations
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Uint8
from b12x._lib.intrinsics import (
    fabs_f32, fmax_f32, pow2_ceil_ue8m0, ue8m0_to_output_scale,
    cvt_f32x4_to_e4m3x4, st_shared_u32, st_shared_u8,
)

@cute.jit
def quantize_registers_to_shared(
    values: cute.Tensor, tid: Int32, valid_rows: Int32,
    payload_base: Int32, scale_base: Int32,
):
    # values[half, 2*nt + j] comes from MMA d[2*half+j].
    # FC1 alone assigns contiguous N32 to each warp. Quad q owns one row,
    # lane c owns columns 2*c + 8*nt in that warp's K32 quantization block.
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    for half in cutlass.range_constexpr(2):
        row = q + Int32(half * 8)
        amax = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(8):
            amax = fmax_f32(amax, fabs_f32(values[half, e]))
        # All 32 lanes participate, including invalid tail-row quads.
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        _, scale_byte = pow2_ceil_ue8m0(amax * cutlass.Float32(1.0 / 448.0))
        inv = ue8m0_to_output_scale(scale_byte)
        for nt in cutlass.range_constexpr(4):
            v0 = values[half, nt * 2] * inv
            v1 = values[half, nt * 2 + 1] * inv
            # Pair adjacent lanes' two values into one aligned 4-byte store.
            # Keep the exchange outside both tail-row and even-lane guards.
            v2 = cute.arch.shuffle_sync_bfly(v0, offset=1)
            v3 = cute.arch.shuffle_sync_bfly(v1, offset=1)
            if row < valid_rows and (c & Int32(1)) == Int32(0):
                col = warp * Int32(32) + Int32(nt * 8) + c * Int32(2)
                st_shared_u32(payload_base + row * Int32(128) + col,
                    cvt_f32x4_to_e4m3x4(v0, v1, v2, v3))
        if row < valid_rows and c == Int32(0):
            st_shared_u8(scale_base + row * Int32(4) + warp, Uint8(scale_byte))

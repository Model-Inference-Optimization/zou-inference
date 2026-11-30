"""Write native MXFP8 intermediate bytes from warp-local BF16-rounded values."""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Int32, Int64, Uint8
from b12x._lib.intrinsics import (
    fabs_f32, fmax_f32, pow2_ceil_ue8m0, ue8m0_to_output_scale,
    cvt_f32x4_to_e4m3x4,
)

@cute.jit
def store_register_block(values: cute.Tensor, destination: cute.Tensor,
        tid: Int32, block_m: Int32, valid_rows: Int32,
        physical_row_base: Int64, rows_capacity: Int32,
        intermediate_tiles: Int32, output_tile: Int32):
    warp = tid >> Int32(5)
    lane = tid & Int32(31)
    q = lane >> Int32(2)
    c = lane & Int32(3)
    words_per_row = intermediate_tiles * Int32(32)
    scale_bytes = cute.recast_tensor(destination, Uint8)
    for half in cutlass.range_constexpr(2):
        row = block_m * Int32(16) + q + Int32(half * 8)
        amax = cutlass.Float32(0.0)
        for e in cutlass.range_constexpr(8):
            amax = fmax_f32(amax, fabs_f32(values[half, e]))
        # All lanes participate; each quad covers one row and one K32 block.
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=1))
        amax = fmax_f32(amax, cute.arch.shuffle_sync_bfly(amax, offset=2))
        _, scale = pow2_ceil_ue8m0(amax * cutlass.Float32(1.0 / 448.0))
        inv = ue8m0_to_output_scale(scale)
        for nt in cutlass.range_constexpr(4):
            v0 = values[half, nt * 2] * inv
            v1 = values[half, nt * 2 + 1] * inv
            v2 = cute.arch.shuffle_sync_bfly(v0, offset=1)
            v3 = cute.arch.shuffle_sync_bfly(v1, offset=1)
            if row < valid_rows and (c & Int32(1)) == Int32(0):
                col = warp * Int32(32) + Int32(nt * 8) + c * Int32(2)
                dst = ((physical_row_base + Int64(row)) * Int64(words_per_row)
                    + Int64(output_tile) * Int64(32) + Int64(col // Int32(4)))
                destination[dst] = cvt_f32x4_to_e4m3x4(v0, v1, v2, v3)
        if row < valid_rows and c == Int32(0):
            # Four warps write four disjoint bytes of the original scale word.
            # This is a byte store, not read-modify-write of the shared word.
            sf_word = (Int64(rows_capacity) * Int64(words_per_row)
                + Int64(output_tile) * Int64(rows_capacity)
                + physical_row_base + Int64(row))
            scale_bytes[sf_word * Int64(4) + Int64(warp)] = scale.to(Uint8)

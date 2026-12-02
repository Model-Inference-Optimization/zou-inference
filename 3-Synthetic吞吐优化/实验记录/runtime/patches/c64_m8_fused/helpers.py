"""No launch entry points: native prepared-shared-byte transpose helpers."""
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32
from b12x._lib.intrinsics import ld_shared_u32, e2m1x8_to_qmma_e2m1x8


@cute.jit
def repacked_four(base: Int32, output_row: Int32, k: Int32, chunks: cutlass.Constexpr):
    """Read 4 E2M1 values from existing [kb,chunk,lane,n8slot] stage."""
    kb = k >> Int32(5)
    chunk = output_row >> Int32(5)
    slot = (output_row & Int32(31)) >> Int32(3)
    source_lane = ((output_row & Int32(7)) << Int32(2)) + ((k & Int32(31)) >> Int32(3))
    word_index = (((kb * Int32(chunks) + chunk) * Int32(32) + source_lane) * Int32(4) + slot)
    packed = ld_shared_u32(base + (word_index << Int32(2)))
    lo, hi = e2m1x8_to_qmma_e2m1x8(packed)
    result = lo
    if (k & Int32(4)) != Int32(0):
        result = hi
    return result

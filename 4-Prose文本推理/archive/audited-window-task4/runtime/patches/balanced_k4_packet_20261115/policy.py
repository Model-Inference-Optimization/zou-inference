"""Explicit K4 target-graph packet envelope, without device imports."""
import os
ALLOWED_ROWS = frozenset([128, 140, 160, 180, 192, 200, 220, 224, 240, 256, 260, 280, 300, 320, 340, 360, 380, 384, 400, 420, 440, 448, 460, 480, 500, 512, 520, 540, 560, 580, 600, 620, 640])
def selected_rows(text=None):
    text=os.environ.get("TASK3_PACKED_FP8_FUSED_ROWS","") if text is None else text
    values=frozenset(int(x) for x in text.split(",") if x.strip())
    if not values or not values.issubset(ALLOWED_ROWS):
        raise ValueError("Explicit qualified K4 packet row set required")
    return values
def use_decode_consumer(total, decode_rows):
    return total <= 512 or total in decode_rows

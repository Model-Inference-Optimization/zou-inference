"""Process-local composition; no edits to installed packages or best source."""
from . import overlay,mixed_overlay,ragged_overlay
def install():
    from structural_combo_20261114 import extension as structural
    from ragged_pipeline_20261114 import extension as ragged_extension
    from mixed_packet_20261114 import policy as packet_policy,overlay as packet
    structural.varlen=overlay
    structural.install_mixed=mixed_overlay.install_worker
    ragged_extension.overlay=ragged_overlay
    packet_policy.MAX_LOCAL_ROWS=8576
    packet_policy.MAX_GLOBAL_ROWS=4*8576
    packet.MAX_GLOBAL_ROWS=4*8576
    return {"capacity":8576,"speculative_tokens":4,"decode_query_bound":5,
            "decode_max_rows":160,"complete_suffix":4096,
            "ragged":"actual per-rank rows; pure decode graphs preserved",
            "base":"balanced_cohort_20261115 + materialized FC1",
            "packet_capture_above512":"existing separate FP8 fallback"}

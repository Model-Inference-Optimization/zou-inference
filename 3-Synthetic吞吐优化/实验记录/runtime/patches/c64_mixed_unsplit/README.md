# Whole mixed eager batches

CPU-gated candidate only; no GPU or full-model qualification yet.

Worker extension: `c64_mixed_unsplit.extension.MixedUnsplitWorkerExtension`.
Explicit env: `SYN_C64_MIXED_UNSPLIT=1`; retain selected K4 packet config and every other env.
Fresh worker required. Do not install into a running service.

This wraps the selected ragged native DP dispatch factory before parent initialization.
When the existing agreed ragged state has two positive lanes and a global maximum
above 160 rows, it changes only descriptor `num_ubatches=1` and clears the lane-only
metadata. Actual full per-rank token counts, eager agreement and draft skip are
preserved. Native runner then builds full attention metadata, native DPMetadata
uses the real uneven counts, and raw model runs once. No max-rank padding, no new
collective, no change to packet transport, weights, attention, draft or sampling.
Pure decode graph dispatch and unsupported/native fallback paths are unchanged.

`verify_cpu.py` executes pinned native ragged dispatch, native draft agreement reuse
and DPMetadata against multiple uneven count vectors on all four ranks. It checks
native runner branch source witnesses and verifies CUDA remains uninitialized.
This proves CPU control flow only. Root controller must run GPU correctness/graph
transition tests, observe actual counters, then unchanged official Synthetic C64.

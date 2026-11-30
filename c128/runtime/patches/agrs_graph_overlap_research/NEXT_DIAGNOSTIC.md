# Next minimal GPU diagnostic

First gate reached real BF16/FP8 AgRs graph capture and rank-consistent comm-stream
collectives. First BF16 replay prepared tensors were exact. The first output
tensor on each rank passed relative-L2/cosine limits but failed the additional
strict elementwise test at 1-7 of 131072 elements (maximum discrepancy
0.00293-0.00391). Remaining lanes/replays are not qualified.

The failed script is retained alongside the raw rank evidence in
results/20261113-shortgate-02/gpu_qualification.py.

The revised script keeps the strict acceptance test unchanged. --diagnose-only
instead records synchronous self-repeats, graph self-repeats, and cross-path
comparisons for each layer before BF16 RS and after it. Dispatch payload,
scales and route IDs must still match exactly. It records maximum error,
relative L2, cosine, strict mismatch count and worst coordinates, and saves the
first sync/graph tensors for each rank under the result directory.

Run only in a coordinator-assigned idle GPU4-7 window:

    timeout --foreground 170s bash run_gpu_qualification.sh <NEW-result-path> \
      --sizes 32,32,32,32 --workspace-lanes 0 --warmup 1 --layers 1 \
      --diagnose-only --diagnose-rounds 3 --timeout-seconds 45

Use absolute server paths for the launcher and result directory. The result path
must be inside this candidate directory. Existing task3 graph-overlap compiler
caches are reused. No model service or production weights are needed.

Interpretation: differences already present in repeated synchronous per-layer
partials implicate the expert kernel's reduction order. Stable partials with
output drift implicate RS/ordering. Cross-path errors materially larger than
both self-repeat distributions remain a correctness failure to fix. The
diagnostic mode always reports diagnostic_only, never a qualification pass.

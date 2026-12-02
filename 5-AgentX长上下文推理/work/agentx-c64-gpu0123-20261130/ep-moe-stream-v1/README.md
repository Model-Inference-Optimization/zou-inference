# MoE stream model overlay

CPU-ready diagnostic source, no service/GPU/model operation run here. Uses the
native cooperative frontend source that passed actual four-rank V3 admission;
model integration remains unqualified until root runs existing full-vocabulary,
long-output/cache/zero-query/uneven-DBO gates and original numeric thresholds.
No performance claim follows from this package's CPU checks.

Stage at W/ep-moe-stream-v1. Parent must be a **new corrected deterministic native
EP TP1/DP4/EP4 + async AgRs + two DBO** package whose receipt and source identity
root pins. The old packed-fp8 packet kernel rejects deterministic output in its
flat launch/factory, so it is deliberately not accepted as an interchangeable
parent. Worker/config are generic to the exact completed parent and retain its
original initialization once; compute_next/root supplies actual parent config,
manifest and communication contract. No parent file/installed source is edited.

`moestream.runtime.install` verifies own/native source, passed actual four-rank
admission controller/rank receipts, actual188/160 and376 grids, numeric/guard
samples and at least one positive measured overlap. Rank1 zero overlap is allowed
because the actual hypothesis is system/rank dependent, never invented allrank
positive overlap. Runtime requires existing parent async callbacks at their exact
path/SHA/function module/class identity and provider `_epdiag=True`.

Only eager native two-ubatch MoE scopes with actual existing CPU DP-count sum>512
switch streams. <=512 path keeps original stream/kernel but records/waits the
shared experts-complete chain so a small peer cannot overlap another expert grid.
Capture and noDBO remain original; captured decode replay bypasses Python. Models'
attention, top-k indexer, compressor and next-layer operations stay on original
main stream. No whole-runner compute-stream rewrite occurs.

At entry, original main records own input ready; lane waits it. Every borrowed
input tensor records the new lane. Native UBatchContext.compute_stream/current
stream temporarily point to lane through native prepare/finalize/yields. Original
prepare receiver's dispatch wait and original finalize receiver's own RS wait are
unchanged. `_fused_experts` waits previous experts-complete, executes native
routed experts/fixedsum and records own complete before finalize enqueues RS.
At most one frontend/FC1/FC2 region runs at once; A's RS can overlap B's experts.
On apply exit main waits own lane done. Output plus native per-ubatch shared
expert output record original main; finally always restores both context stream
fields and TLS current stream. Exception is retained and not waived.

`frontend.py` creates a private clone of real native factory, dataclass class
binding and compile cache/namespace. Candidate only changes frontend grid to160;
FC1/FC2 still receive188 and launch376. Ordinary pre-model eager warmup compiles
both native/candidate without running candidate; capture never JITs a new one.
Scope arms candidate only inside moved routed experts. Original route clear,
local map, FP4/FP8 math and native topk reduction stay with corrected parent.
No standalone factory global route-clear wrapper is reused.

Parent communication contract shape (actual file path/SHA, no placeholder used):

```json
{
  "deterministic_native_ep": true,
  "receiver_waits_preserved": true,
  "prepare_async": {
    "module": "vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep",
    "class": "MoEPrepareAndFinalizeNaiveDPEPModular",
    "function_module": "EXACT_PARENT_CALLBACK_MODULE",
    "path": "/EXACT/IMMUTABLE/PARENT/ASYNC_SOURCE.py",
    "sha256": "ACTUAL_SHA256"
  },
  "finalize_async": {"module":"...","class":"...","function_module":"...","path":"...","sha256":"..."}
}
```

Root first creates corrected parent config for the intended fresh run ID, then:

```bash
python3 -B /W/ep-moe-stream-v1/build_config.py \
  --parent-config /W/configs/ACTUAL-FRESH-PARENT.json \
  --parent-config-sha ACTUAL_SHA --parent-package /W/ACTUAL-PARENT \
  --parent-manifest-sha ACTUAL_SHA \
  --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
  --admission-sha ACTUAL_SHA --parent-contract /ACTUAL/PARENT-CONTRACT.json \
  --output /W/configs/ACTUAL-FRESH-MOE-CHILD.json
```

No launcher included. Root uses exact-owned lifecycle; include parent/child/native
source and real admission receipts in launch source lock. Inherit original
stable selector GPU receipt/model-correctness gate, K5/4100in/1024out/C64/formal
window/cache requirements as appropriate; no scoring parameter is changed here.
After readiness require `task4_moe_stream_status` active and failures empty;
then original parent numerical/quality controls twice, status after every stage,
trace both eager lanes and verify actual RS/frontend overlap before formal run.
Potential native DBO exceptions park a peer; root watchdog remains mandatory.
CPU state machine checks cannot establish distributed progress or model quality.

CPU validation: `python3 -B -m unittest test_cpu -v` (8 checks). No CUDA imports.

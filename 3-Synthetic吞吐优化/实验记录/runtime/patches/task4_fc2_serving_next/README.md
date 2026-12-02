# FC2 coverage follow-up (inactive)

This independent package fixes a serving dispatch coverage defect without changing the FC2 kernel or active candidate. The frozen loader accepted three native `_DynamicMoEW4A8Launch` modules but omitted the actual `task3_fusion_impl` and `task3_fp8_impl` aliases. Saved cache manifests show native H4096/I2048/E64 external materialized FC2 compiled through both omitted aliases with the original phase2, while reviewed packet launches contain the candidate phase2 and FC2 compile closure.

`integration.py` retains all constructor, dimensions, external-materialized, repacked, scale layout/dtype, route dtype and BF16 output guards. It explicitly vets five launcher classes by module identity, exact file path/hash, original decorated code filename, and full argument signature. The installed CuTe decorator uses `functools.wraps`; its preprocessor saves `_original_code`, which the code-origin check handles. A reused module name alone is insufficient. A new compile-key namespace/version binds the candidate, serving source closure and launcher contracts. No GPU math, argument ordering, route map or epilogue was changed.

New counters show compile attempts/successes/fallback reasons by exact launcher origin/source M plus actual external FC1/FC2 and repacked flags. The saved 22 factory constructions,20 fallbacks and2 qualified frontends do not mean20 executed FC2 misses. Constructors create inert phase2 objects even for nonsplit frontends. Current cache examples prove missing-alias false negatives, but shared caches and compile counts cannot establish per-request frequency or runtime source-M distribution.

CPU checks:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_serving_next/verify_cpu.py
PYTHONDONTWRITEBYTECODE=1 python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_serving_next/audit_cache_cpu.py
```

The test compiles each real source class AST with an inert wrapping decorator, executes the actual FC1 and next-FC2 installers against stand-ins, binds all five actual signatures over M16/64/128 and scalar/per-expert global scales, reproduces old rejection for both omitted aliases, checks unsupported modes/dtypes/dimensions, stale identity/hash/signature/code-origin rejection, transformed-code provenance, source-key nesting, counters and exact independent extension hook order. It never executes a JIT body, imports CUDA or torch, or creates a GPU-evidence file. Numerical gate fixtures stay in memory and are explicitly test fixtures.

Fresh-worker entry (not launched):

```text
--worker-extension-cls task4_fc2_serving_next.extension.FC2CoverageWorkerExtension
TASK3_WORKER_EXTENSION_CLS=task4_fc2_serving_next.extension.FC2CoverageWorkerExtension
TASK4_FC2_SERVING_NEXT=1
TASK4_FC2_METADATA=1
TASK4_FC2_METADATA_GATE=/home/zoujiarui/aiinfra/task4/results/operator-next-screen-20261121T090749Z/fc2-e64/summary.json
```

Use the new loader in place of the frozen FC2 loader, after retained FC1 installation and before model/graphs. Do not stack both FC2 installers. The independent extension retains the selected second/third attention, cap, packet/graph, ragged indexer, FC1 and optional vector packet hooks. It emits `[task4-fc2-coverage]` and preserves FC2 status RPC/pipeline state. It requires explicit new flag and cannot hot-switch captured graphs.

The existing full E64 kernel gate is compatible because candidate and epilogue source bytes are unchanged. `verify_gate` still rejects incomplete/stale/E8-only evidence. This does not qualify the newly covered launcher compositions: future parent-owned GPU integration/correctness, graph changed-input tests and one locked all-three-profile/full-concurrency suite remain required. No speed or model-quality claim is made. All current/live/pinned sources remain unchanged.

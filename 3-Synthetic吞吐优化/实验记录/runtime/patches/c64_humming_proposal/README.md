# Humming worker / scheduler proposal

This is a **local proposal**, not an installed or GPU-qualified candidate. No server files, processes, settings, benchmark jobs or GPU state were changed by this subtask. All remote work was bounded read-only source access. Only root may transfer, review and schedule GPU work.

## Layout

- `c64_humming/`: isolated candidate worker + CPU scheduler + sparse q5 attention metadata.
- `startup/sitecustomize.py`: early **config-only** AgRs/DBO allowlist, explicitly limited to true Humming + TP1/DP4/EP4. Does not import original task4 `reference_bootstrap.py`.
- `make_config.py`: root-run prepare-only script, creates new config/results/temp paths; never launches service.
- `validate_native_cpu.py`: proposed native parser/config/AST gate. Requires the full candidate environment **before Python starts**. Has not run against remote Python; syntax only checked locally.
- `verify_static.py`, `static-check.json`: completed local CPU checks without importing torch/vLLM.
- `source-snapshot.json`, `native-extra.json`: read-only native and existing patch sources for audit; these are local evidence, not runtime dependencies and need not be uploaded.

When root decides to test, place the package at `<R>/runtime/patches/c64_humming/` and its startup module at `<R>/runtime/humming_startup/sitecustomize.py`. R is the existing isolated `syn-c64-gpu0123-20261127` workroot. Runtime root is derived from `__file__`; no literal experiment path rewriting is needed. **Do not include `<R>/runtime` on PYTHONPATH**, because its old sitecustomize rewrites paths and invokes B12X-oriented hooks.

## What is retained, separated and changed

Retained from the existing selected source semantics:

- attention TP1 / DP4 / EP4; K4, q5 bounded nonadaptive varlen target FULL graphs; 32 requests and 8,576 token budget per DP engine;
- indexer device QSL/zero-query dummy/scatter-bound correctness patches;
- 512 MiB sparse attention workspace capacity for max-model-len327680;
- two-lane aligned positions/slots and token-to-request maps;
- per-rank immutable admission quota and 30s wall-cohort CPU scheduling, transformed from the exact pinned native Scheduler.schedule;
- actual per-rank ragged eager lane counts, graph decode unchanged;
- pinned AgRs async adapter using native prepare/finalize with backend-independent quantization handling;
- immediate DBO exceptions for retained failure evidence.

Changed:

- Native Humming MoE, explicit MoE activation `mxfp8` (native Humming defaults may be BF16). Original checkpoint MXFP4 weight payload/UE8M0 scales remain the input; no new checkpoint is created.
- Native Humming quantizes MXFP8 **after** dispatch/route permutation. Source `_prequantizes_dispatch_activation` only accepts blockFP8/group128, so MXFP8 uses BF16 dispatch. Current B12X FP8 packet advantage is absent; this is a real transport difference, not hidden by labels.
- No B12X adapter, expert-map consumer, packet launch, FC1 register quantization, gather-pool or whole-decode packet graph hook is imported.
- Native sparse prefill stays native; the optional custom FullTile stream prefill overlay is not copied in this minimal branch. If gate results justify whole-model integration, its backend-independent attention math can be separately reviewed/requalified. Do not attribute every end-to-end difference solely to Humming arithmetic.
- Actual all43layer class/scheme/clamp/expert ownership metadata must be checked on GPU. A truthful `kernel_config.moe_backend='humming'` gate replaces the old hardcoded B12X gate. It never pretends to be B12X.

## Important ordering detail from source review

The selected baseline currently installs `mixed_overlay` before `ragged_overlay`. The latter rebuilds `sync_cudagraph_and_dp_padding` from the pinned native source, replacing the previous mixed-consensus function. The proposal preserves this **effective baseline order**, rather than silently combining both source transformations. Its final active DP function therefore uses native threshold choice plus the ragged eager branch. `mixed` installation metadata alone is not proof its earlier dispatch function survives. Both are recorded in the candidate status; root should verify live function identity and actual DBO lane counts.

## Environment

Use a clean environment, **remove all inherited TASK3_* and TASK4_* first**, then the config generator whitelist. Required:

```
CUDA_VISIBLE_DEVICES=0,1,2,3
TASK4_RUNTIME=0
SYN_HUMMING_STARTUP=1
PYTHONPATH=<R>/runtime/humming_startup:<R>/runtime/patches
PYTHONDONTWRITEBYTECODE=1
TASK3_DBO_ALIGN_TOKEN_MAPS=1
TASK3_RAGGED_PIPELINE=1
TASK3_MIXED_DBO_CONSENSUS=1
TASK3_SPARSE_ZERO_QUERY_NIGHTLY=1
TASK3_SPEC_ADAPTIVE_VERIFICATION=0
TASK3_PHASE_COORD=1
TASK3_PHASE_RUN_DIR=<R>/runtime/cache/<fresh-id>/phase
TASK3_PHASE_TIMEOUT_MS=25
TASK3_PHASE_POLICY=wall_cohort
TASK3_PHASE_MAX_WAIT_MS=10000
TASK3_PHASE_MAX_DELAY_STEPS=2
SYN_COHORT_MAX_WAIT_MS=30000
```

The zeroquery flag above is a validated compatibility intent; the candidate extension installs its isolated `zero_query.py` directly. TASK4_RUNTIME must stay0. Position/token alignment and async transport also install explicitly inside the worker before model construction. Early startup patches only config acceptance; native source already supports DBO+spec and its old speculative-feature-string filter is unnecessary.

Explicitly disable/remove **all** original B12X/packet flags, especially:

```
TASK3_ENABLE_B12X_EP_RESEARCH
TASK3_B12X_EP_FUSED_MAP
TASK3_AGRS_FP8_RESEARCH
TASK3_AGRS_FP8_ASYNC_BRIDGE
TASK3_AGRS_ASYNC_NIGHTLY
TASK3_ENABLE_AGRS_ASYNC
TASK3_PACKET_GRAPH_OVERLAP
TASK3_PACKET_GRAPH_WHOLE_DECODE
TASK3_SM120_VARLEN_INDEXER
TASK3_ADAPTIVE_SM120
TASK3_SPARSE_ZERO_QUERY
TASK3_MHC_SINGLE_PASS
TASK3_C128_QUERYGROUP
```

The extension rejects enabled conflicts. Inherited B12X quantization env overrides and VLLM_HUMMING_INPUT_QUANT_CONFIG should also be absent; confirm effective quantization from actual layers, rather than assuming the CLI override won.

The generated config retains model/port18011/API name/DSpark standard rejection/FP8 KV and indexer/block256/NCCLSimple8/fullmeasure contract. It uses a native vllm binary PATH, never the old wrapper which injects the B12X scheduler. Candidate caches and coordinator state are fresh. GPU4–7 must never be used, queried for resource availability, signaled or affected.

## Completed static checks

`python3 /tmp/humming-worker-proposal/verify_static.py` passed locally:

- AST of all proposal sources;
- proposal SHA verification;
- truthful Humming eligibility plus6 negative configs;
- exact q5 indexer build and runner-input AST replacements;
- configallowlist injection only for truthful Humming topology;
- composed native full-suffix K4 schedule text transformation;
-60ragged vectors with partition conservation;
-3four-peer CPU rendezvous epochs with identical committed decisions;
- no torch/vLLM import and no CUDA initialization.

These checks do **not** establish native runtime parser compatibility or GPU correctness. `validate_native_cpu.py` is ready for root review/run after candidate-only files are placed. Set the entire config environment for the subprocess at startup; do not set env after Python/sitecustomize imported.

## Required before formal measurement

1. Parent's standalone real-weight Humming gate must pass numerical/changed-input/eager/graph/two-lane guards and complete-chain timing. This worker proposal does not replace that gate.
2. Run native parser CPU gate with CUDA initialization forbidden. Verify HFconfig unchanged, mxfp8 intent, all native/candidate source hashes, and no B12X patch module loaded.
3. Fresh service on physical0–3 only. Actual metadata must verify all4ranks,43layers, E64 ownership, backend class/module, originalweights and Humming MXFP8 input schema, clamp10, active q5varlen, distinct lane workspace. Do not expect `/collective_rpc` to return all DP results: write perrank evidence once through the RPC.
4. Use the existing74transition canary including short/mixed/C64/short-after. Original shared canary can call `task3_execution_pipeline_status` and `task3_nonadaptive_varlen_status`; both implemented. Check expected counts, cache0 and no errors. It is a shape/smoke check, not accuracy certification.
5. Only then unchanged `bench_c64.py`/`audit_c64.py`, C64 formal120s,actual4100/1024/cache0,8artifacts. Warm repeat only if warranted. Report windows distinctly from drain-complete tps. Neither predicted microgain nor transient decode peak establishes5000.
6. Keep numeric failures, parser failures, logs and original results. Stop only exact owned idle service when root changes candidate.

## Known limitations / risks

- No GPU, service, native parser or whole-model experiment run by this subtask.
- Humming native quantization and reduction order differ; current baseline itself has unresolved fullmodel repeatedlogit drift, so outputsuccess/approximateacceptance is not fullquality proof.
- Original async AgRs adapter claims backend-independent handling, but Humming grouped-permute scratch and two simultaneous DBO lanes remain unverified. Its support predicate alone does not prove safe concurrency.
- Isolated package currently has28runtime Python modules because the necessary scheduler/source transforms and correctness alignment utilities are copied with their own namespaces. It deliberately avoids importing the whole baseline inheritance tree or mutating global B12X source objects.
- Bytecode/source wrappers and cache identity may need adjustment after native parser review. Fail closed on hash/anchor drift; do not patch installed files.
- No evidence predicts5000 tok/s. Compare fullchain before spending another long whole-model startup.

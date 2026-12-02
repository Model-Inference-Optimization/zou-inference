# Task4 DSV4 prefill KV L2 retention candidate

Inactive. Current baseline service/config/sitecustomize were not changed. No GPU execution.

## Exact change
For the DSV4/H64 MG prefill kernel only, change the KV bulk-copy cache hint from L2 evict_first to evict_last. Both general masked and fixed full-tile instantiations reuse prefill_mg_impl, so the change covers both. Other model/head combinations retain the original hint. Indices, arithmetic, softmax, sink, FP8/BF16 conversion, synchronization and output layout are unchanged.

A DSV4/H64 query currently launches two CTAs (32 heads each); both fetch the same KV indices. Nearby text queries also overlap their SWA window. Retention is an opportunity, not evidence of current HBM saturation. It may regress when independent histories and concurrent MoE weights compete for L2.

## Isolation
prepare.py copied only 62 CUDA headers (548 KB) into this server task4 folder and one dispatcher TU. No model files copied. Hashes pinned in manifest.json.
The one semantic CUDA edit is include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh.
integration.py creates a distinct task4_sparse_mla_sm120_l2_* JIT module. Only the prefill dispatcher TU changes, keeping all 13 original ABI sources and compiler flags. Local include directories precede package headers; the copied dispatcher explicitly includes the local launch header.

cpu-evidence.json checks source and factory invariants. real-factory-cpu-evidence.json confirms actual installed FlashInfer factory composition with CUDA hidden/uninitialized. These are not CUDA compile/numerical tests.

## Explicit fresh-process activation
Before any sparse-MLA module load, call task4_attention_l2.integration.install().
No environment toggle/startup hook has been installed. install refuses an already-loaded module and does not itself compile/load CUDA.
Keep FLASHINFER_WORKSPACE_BASE, TMPDIR and compiler caches under task4. Precompile offline with explicit SM120a and restricted CPU parallelism before an official run.

## Required next checks
1. Same packed FP8 cache/Q/indices/sink, baseline and candidate: masked C128 and fixed C4, rows 64/256/1024/4288, two independent requests, boundary/zero-length rows, page permutations and graph replay. Require identical outputs/LSE (cache hints do not justify numerical differences).
2. Alternate baseline/candidate timing on the same allowed GPU, with representative co-resident working sets; not only empty-cache microbenchmarks.
3. Fresh-service activation log and trace proof, then all three official profiles under one config and matched runner/profile hashes.
4. If kernel improves but full score does not, inspect whether MoE/indexer cache eviction or rank imbalance offsets it; do not promote one kernel result.

## Offline CUDA compile
compile_cpu.py passed with explicit SM120a, CUDA hidden, no module load/launch, nice 15, single nvcc thread (21.12 s). compile-cpu-evidence.json and compile-cpu.log retain evidence. Two standalone probe setup failures (vendored CCCL include order; relaxed constexpr flag) were repaired and retained separately. GPU numerical/performance verification remains pending.

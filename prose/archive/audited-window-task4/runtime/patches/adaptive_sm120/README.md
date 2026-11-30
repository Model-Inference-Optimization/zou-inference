# Task3 adaptive DSpark on SM120

This is an inert, process-local overlay for the installed official V4-Flash-0731,
TP1 / DP4 / EP4 environment. It has not been activated in the task service.
The shared vLLM installation is unchanged. Import does not install anything.

## Source and scope

Mechanisms are ported from `yhfgyyf/vllm-deepseek-v4-sm89` main commit
`e9bb00a28e433a3b80b81f80ea4de45822d88e20` (2026-11-11), particularly:

- `vllm/v1/attention/backends/mla/indexer.py`: dedicated V4 metadata builder,
  SM120 device-ragged/varlen metadata and capture-safe scatter upper bounds.
- `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`: adaptive FULL mixed
  decode thresholds for MLA and SWA metadata builders.
- Existing installed AdaptiveVerificationManager, cost profiling and DSpark
  confidence-head implementation are reused, not replaced.

The source SHA256 pins in `adaptive_sm120.py` are for the task server's
installed vLLM. Mismatches abort before installing replacements.
This does not upgrade Torch, Triton, FlashInfer or DeepGEMM. SM120 kernels must
already implement `indices=` in paged MQA; the GPU canary verifies that.

Supports official `deepseek_v4` + `dspark`, TP1 / PP1 / DCP1 / PCP1.
DP and EP are retained. LoRA and other backends are not newly enabled.
It leaves B12x MoE/kernel hooks and AgRs prepare/finalize untouched.
DBO DeepGEMM must use a consistent SM count; in the current task configuration
keep `TASK3_DBO_COMM_SMS=0` until a separate SM partition fix is validated.

## Entry point and configuration

The parent agent owns `sitecustomize.py`. It should explicitly load this module
from this directory and call `install(enable_dbo=True)` after existing task
overlays, or call `install_from_env()` with:

```text
TASK3_ADAPTIVE_SM120=1
TASK3_ADAPTIVE_DBO_BOUNDARIES=1
```

These variables do nothing until that entry point is loaded. For standalone
adaptive testing use `install(enable_dbo=False)` and keep DBO off. When DBO is
configured without its boundary patch, the builder fails rather than using
incorrect CPU placeholder request boundaries.

Minimum service change to the current fixed K5 anchor:

```json
{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}
```

Use a graph configuration containing FULL, initially the existing graph256
budget with `cudagraph_mode=FULL`. The current official V2 runner may resolve
this into a separate FULL decode route plus piecewise/eager prefills; the
overlay supports that existing behavior. It does not claim every prefill is
captured. Do not use `--enforce-eager`.

Read-only checkpoint inspection found `mtp.2.confidence_head.proj.weight` in
the official 0731 checkpoint index. Its config has dspark_block_size=5,
target_layer_ids=[40,41,42], hidden_size=4096. The model loader can disable the
head if actual weights are not loaded, so confirm the running speculator's
`use_confidence_head` and nonconstant confidence output during model acceptance.

Cost profiling defaults to 8192 synthetic context tokens. For long-history
acceptance, set `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` to a
representative context (e.g. 32768 or 131072) and preserve the same value during
comparisons. An operator-only indexer benchmark is not a target+draft cost curve.

## DBO boundary behavior

The host's adaptive query lengths are an even placeholder distribution; the
GPU chooses nonuniform true lengths. Original DBO request slicing therefore
can omit the real owner of tokens across the split.

For FULL graph runs, both microbatches retain every padded request and read
the same request block tables. Each has its original disjoint token window.
GPU query offsets are clipped into that window. Each request's seq_len is
reduced by its own right truncation, and zero-query requests receive seq_len=0.
Capture and replay have fixed request coverage and addresses, with no D2H copy.
Sampling/drafting still happen on the whole merged target output, once.
The existing recursive auxiliary merge and aux guard remain necessary.

For eager/mixed runs above graph coverage, a local InputBatch forward view
receives exact host query offsets via one synchronous D2H copy. DBO remains
active and the original bounded prefill chunking remains intact. This is a
deliberate correctness-first overhead for graph-external steps; it does not
alter the full-batch sampler's placeholder arrays. A future asynchronous
admitted-count copy can remove this synchronization after correctness is shown.

## Validation

Completed on the server with all GPUs hidden:

```bash
CUDA_VISIBLE_DEVICES='' /home/zoujiarui/aiinfra/.venv/bin/python verify_cpu_contract.py
```

Nine groups passed, and `torch.cuda.is_initialized()` stayed false. The
tests exercise the actual transformed installed builder with CPU implementations
of its device kernels: dependency pins, backend-specific gating, bounded eager
thresholds, [3,1,0,5] GPU vs [2,2,0,5] CPU lengths, C4 compression, zero queries,
FULL DBO owner coverage, four skewed allocations, the actual UBatchRunner.prepare
wrapper in eager and FULL modes, a ban on FULL host copies, preservation of the
whole-batch sampler's CPU placeholders, context reset and source-anchor rejection.

The parent controls GPU execution. Component GPU canary, not run by this agent:

```bash
CUDA_VISIBLE_DEVICES=4 TASK3_DBO_COMM_SMS=0 \
  /home/zoujiarui/aiinfra/.venv/bin/python cuda_canary.py \
  --contexts 8192,32768,131072 --replays 12 \
  --output /home/zoujiarui/aiinfra/task3/results/adaptive-sm120-canary-UNIQUE.json
```

It checks native SM120 varlen DeepGEMM against independent dequantized math,
production metadata, changing graph query distributions and changing query
values, zero-query/padding rows, exact fresh-eager comparison, and changed-input
DBO boundary graphs. It does not run real DBO threads, load the model or certify
full-service correctness. Full-service acceptance must compare fixed K5 vs
adaptive K5 on identical C128 histories, test mixed/chunked prefill and graph
transitions, confirm aux head/merged contexts, measure useful accepted tokens,
and preserve both failed and successful runs. No throughput improvement is claimed.

# SM120 varlen indexer experiment — inactive

This directory is a task3-owned prototype. It has not been added to the launcher,
sitecustomize, or a running worker. No shared vLLM, DeepGEMM, FlashInfer, weights,
workload, or service was changed. No GPU run was performed.

## Actual current data flow

Source root: `/home/zoujiarui/aiinfra/.venv/lib/python3.12/site-packages/vllm`.
`models/deepseek_v4/attention.py:298` creates indexers only on ratio-4 layers.
There are 21 such target layers; SWA and ratio-128 layers do not use this indexer.
`DeepseekV4Indexer:995` passes max_model_len / 4 = 33024 to SparseAttnIndexer.

At DP4/TP1, K5 and 32 requests/rank, Q has 192 query rows, 64 heads and head_dim128.
`v1/attention/backends/mla/indexer.py:932` allows varlen only on SM100; :957
allows SM120 native next_n only in {1,2}, so current K5 gets 192 independent rows.
Each query's context length is divided by4; repeated block tables point at the
same history for its6 queries. No request sharing or visibility approximation.

`layers/sparse_attn_indexer.py:825` calls `fp8_fp4_paged_mqa_logits` and :869
runs a separate top-k. Auto top-k resolves to persistent_topk on SM120.
Dense FP32 logits DO remain, but their width is33024, not132096:192*33024*4 =
25,362,432 bytes =24.1875MiB per target indexer (peak allocation; not all layers
resident simultaneously). The earlier96MiB estimate ignored C4 compression.

Prefill4Ki: gathered FP8 compressed KV (typically32768 rows for one128Ki request)
goes to native `sm120_fp8_mqa_logits`, then `top_k_per_row_prefill`. A single4096
query chunk at32768 columns is512MiB; the512MiB logits budget and multi-request
chunker may split it. It is ALREADY an FP8 MMA/TMA kernel with fused weighted
ReLU/head reduction/scale. It is not the old unfused Torch fallback improved by
Infatoshi. Do not expect their61x kernel result here or blindly replace DeepGEMM.

## Concrete optimization

Bundled DeepGEMM already implements `sm120_fp8_paged_mqa_logits<...,kIsVarlen>`.
`_C.py:171` accepts `indices`; scheduler `sm120_paged_mqa_logits.cuh` pairs adjacent
rows belonging to the same request, loads a KV tile once per pair, and evaluates
two Q rows. Its source handles zero contexts, odd groups, and padding sentinels.
Current vLLM capability dispatch prevents using it.

Read-only inspection of the installed `_C_extension.abi3.so` also finds the
varlen host constraint `(arch_major == 10 or arch_major == 12) and next_n == 1`,
the indices validation, and SM120 varlen template names. This strengthens the
ABI evidence beyond headers; only an actual CUDA call can confirm dispatch.

`sm120_varlen_indexer.install()` only wraps `_supports_varlen_paged_mqa_logits`:
SM100 behavior is preserved; SM120 is added only for official V4-shaped FP8
DP4/TP1/EP4/DCP1/PCP1 fixed DSparkK5 configurations. It reuses vLLM's existing
`_indexer_decode_metadata_kernel`, which emits per-row causal lengths, repeated
block tables, and request-owner indices, then passes indices to existing
DeepGEMM metadata+MQA calls. It keeps ALWAYS CUDA-graph support and avoids the
uniform-only constraint of merely turning on native next_n6.

For32 requests ×6 queries,192 one-query atoms become96 paired atoms;16-request
microbatches go96→48. KV tile fetches can be shared by2 Qs. FLOPs, logits bytes,
top-k, and model semantics remain unchanged. This is an opportunity, not a
measured2x kernel or end-to-end claim. Registers/TMA/scheduling and actual cache
reuse may limit or reverse the benefit.

## Validation to run on the next available GPU slot

1. Direct DeepGEMM old-vs-varlen calls with SAME FP8Q/KV/weights and strided
   pages: C=1,16,32; qlens1..6, [0,1,3,6], graph padding; compressed contexts near
   page boundaries and31744..33024. Compare only each row's valid prefix, since
   clean_logits=False intentionally leaves other columns unspecified. Check
   top-k sets, especially ties and per-position floor(length/4) boundaries.
   Confirm compiled host ABI dispatches SM120 varlen, not merely that headers exist.
2. Replay graphs while varying seq lengths/owner indices within capture shape;
   confirm no CUDA allocation/sync or inference JIT and no poisoned padding reads.
3. Worker short model canary with patch installed before builders; expected log
   supports_varlen=True. Same corpus prompts/output length/cache counts as baseline.
4. Full contract run once numeric/graph issues are repaired. Pair the same256
   formal prompt hashes. Compare full wall, TTFT, acceptance, and profiler kernel
   duration. Retain failures and repair concrete ABI/metadata/kernel bugs.

`verify_cpu_contract.py` checks import laziness, scope, existing-SM100 preservation,
idempotence and causal/pairing semantics across206 ragged/padded cases. This is not
CUDA/NCCL/model numerical validation. `install()` is not called by this test.

## Executable direct-kernel canary (prepared; GPU NOT run)

`gpu_canary.py` defaults to a standard-library-only JSON plan. It is a standalone
driver, does not install this prototype and does not modify the shared runtime.
Six cases cover C1/C16/C32 K5, ragged1..6 queries, odd/padded rows, short/page/top-k
boundaries, and zero contexts. KV uses planar FP8 values plus FP32 scales and a
3x outer-page stride. Every old/varlen pair shares identical inputs.

The execute path calls the installed DeepGEMM scheduling metadata and logits
operators plus the actual vLLM persistent_topk operator. It compares every valid
logit (atol2e-4,rtol2e-5), exact sorted top-k sets, index validity/uniqueness and
-1 padding. It warms JIT outside capture, captures both complete kernel paths,
then changes lengths/owners/page mappings in place and replays the same graphs.
It records graph replay kernel timings, source hashes and failures to a new
task3/results directory. These timings are synthetic kernel measurements, not
model throughput or an end-to-end task3 score. This does not verify the vLLM
builder activation path; the short worker canary remains a separate requirement.

Only run during a parent-coordinated idle GPU slot. The script rejects any
CUDA_VISIBLE_DEVICES other than4,5,6,7 and rejects an occupied selected physical
GPU before importing torch. `--device 0` means physicalGPU4.

```sh
/home/zoujiarui/aiinfra/.venv/bin/python runtime/patches/indexer_research/gpu_canary.py --plan
CUDA_VISIBLE_DEVICES=4,5,6,7 /home/zoujiarui/aiinfra/.venv/bin/python runtime/patches/indexer_research/gpu_canary.py --execute --device 0
```

Preparation validation: Python AST parse, six-case CPU plan invariants and lazy
import checks passed. No GPU execution, numerical pass or speedup is claimed.

## Explicit activation example (NOT executed)

Import this module by its file path in task3's worker startup and call `install()`
before model/metadata construction. Do not hot-patch existing builders: they cache
supports_varlen at construction. Shared source hashes are checked by install.
No environment variable has been added or enabled by this prototype.

# SM89/SM120 repository mechanism review for task3

Research source: uploaded source archive plus public GitHub metadata, read
2026-11-12. Repository `yhfgyyf/vllm-deepseek-v4-sm89` explicitly supports
SM120 as well as SM89. The architecture in its name is not an exclusion rule.

## Exact identity and measurement boundaries

- Main: `e9bb00a28e433a3b80b81f80ea4de45822d88e20`, 2026-11-11.
  Tuned L20 baseline commit: `79c9317f4afd2f97eac61a907a3276a3352f3621`.
- Integrated upstream framework: `3213796cd32df625a0669e9423acb397b627b790`,
  checked 2026-11-09. Torch 2.14 / Triton 3.8 / FlashInfer 0.7.3.
- Released vision12 runtime source: `8e91ca5082c7c21dbdf1f03ae576fdca6c572072`.
  It predates K1/K2/K3 tuning. FlashInfer vision3 also predates that tuning.
- The latest Q evidence is **V4.1 on 8 L20**, target TP4/PP2, EP, DSpark TP4
  on the second stage, K5 probabilistic/block/adaptive, C4, MBT8192,
  FULL_AND_PIECEWISE capture48, FP8 KV block128, 2GiB KV/worker,
  CED + Engram CPU offload + prefix caching + decode PCIe IPC.
- Q C4: three 40-request LongSWE batches, each 1,335,265 input / 40,960
  output tokens, zero prefix hits or preemption. Aggregate output throughput
  149.300/150.297/147.272 tokens/s, mean148.956±1.541 vs A125.040±2.332
  (+19.13%). Wall time includes prefill, queue, decode, drain; excludes startup
  and warmup. Not interleaved A/B/A, not pure decode, not a task-accuracy score.
- Q C1: 8K/32K/128K input, 512 output, acceptance-matched pairs (≤1 percentage
  point acceptance difference), ≈+12.7/13.0/12.8% paired decode gains vs A.
  K1/K2/K3 together vs P then IPC Q give ≈+5.5/6.6/5.2% incremental gains.
- Q SM120 evidence is one GPU, 19 attention/3 mHC/3 dense cases and71 graph
  checks. K1/K2 preserve the old SM120 dispatch; K3 does not select its SM89
  kernel. Multi-GPU SM120 IPC and Q full-model serving are unverified.
- Separate September SM120 V4.1 evidence: 4×96GB, TP4/EP, Engram CPU,
  CED+DSpark5 adaptive+FULL; 8K→512, C10,200 random requests,296.61 aggregate
  output tokens/s including prefill/decode,200/200 success,zero prefix hits.
  No matched same-load baseline; cannot infer adaptive speedup.
- C1 September V4.1 decode rates:267.11/271.67/80.00 tokens/s at8K/32K/128K.
  DSpark acceptance84.11/85.89/4.64%;128K exposes content-dependent collapse.
- `benchmark_dsv4_adaptive_indexer.py` explicitly measures production indexer
  logits+top-k only. It excludes target layers, draft model, acceptance and
  scheduling; never use its output as an adaptive full-model cost curve.

## Six implementation decisions for official0731 TP1/DP4/EP4 C128

1. **Port SM120 adaptive metadata and graph bounds now (implemented inert).**
   Current task installation already has AdaptiveVerificationManager and the
   confidence head, but its V4 indexer permits device/CPU query-length mismatch
   only through ROCm/SM90/SM100 paths. Repository adds SM120+DeepGEMM varlen,
   dedicated builder/ALWAYS graph support, FULL mixed MLA/SWA thresholds,
   bounded graph-external prefill, and capture scatter width based on maximum
   real query width rather than one-token dummy capture. `adaptive_sm120.py`
   ports these mechanisms into existing interfaces and pins every touched
   dependency. No binary or global installation replacement is required.
   Underlying native varlen kernel support still requires GPU canary acceptance.

2. **Make adaptive+DBO request ownership correct (implemented inert, extra
   engineering beyond that fork's simple metadata port).** CPU adaptive query
   lengths are placeholder even splits, while the GPU reassigns slots by
   survival probability. Existing CPU-based microbatch request ranges can omit
   a token's true owner. FULL graphs now retain all requests in each microbatch
   and GPU-clip query windows/seq_lens, including zero-query masking. Eager
   graph-external steps locally copy exact offsets to the host to preserve the
   bounded prefill planner and DBO. This copy is a measured future optimization
   target, not an excuse to disable DBO. Existing recursive aux merge remains
   required; DSpark drafts once after the target microbatches merge.

3. **Calibrate adaptive cost at real context and check admitted-token economics
   (existing capability; configure and measure).** Official0731 has
   `mtp.2.confidence_head.proj.weight`, block_size5, target layers40/41/42,
   hidden4096. Keep fixedK5 as A and enable adaptiveK5 as B with probabilistic
   drafts/block rejection/FULL decode. Set
   `VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN` to representative history
   rather than blindly8192, then compare identical C128 histories. Count
   proposed, admitted-to-verify, accepted, client-returned tokens separately;
   native proposed metrics can include slots trimmed by adaptive. Track graph
   padding/bucket use, cost-curve tails and per-rank load, not only acceptance.

4. **Consider repository's fused survival-budget allocation after correctness
   (portable independent follow-up).** Current installation uses
   torch.compile(cumprod→masked topk→index_fill→sum). Repository replaces this
   with a preallocated-scratch Triton kernel, ordered positive-float bits,
   threshold search and request-order tie allocation. It reduces allocations
   and variable-budget compile pressure without changing the confidence model.
   Port as a separate optional patch; verify exact slot budgets, valid prefixes,
   scheduled capacities, tied/zero probabilities, and many request counts.
   This is not included in the first overlay so adaptive path correctness and
   budget-kernel performance can be isolated.

5. **Reuse launch-tuning methodology for SM120/4096 rather than Ada constants
   (requires component engineering).** Q K1 attention split/unified tiling,
   K2 mHC8-way projection and K3 MXFP8 split-K target Ada/V4.1 hidden5120.
   They deliberately leave SM120 selection unchanged. Re-measure official0731
   hidden4096, FP8/FP4 expert shapes, local32-ish requests and K5 query rows on
   actual SM120, compare native/B12x/oracle under changed-input graphs, then
   select kernels by shape. Source paths:
   `model_executor/kernels/mhc/deepseek_v41.py`,
   `model_executor/kernels/linear/mxfp8/ada.py`, and native FI recipe.
   Existing B12x and current AgRs overlay already provide independent hooks.

6. **Treat CPU offload and PCIe IPC as specific mechanisms, not magic switches
   (useful research; different applicability).** Engram's ≈200GB V4.1 tables
   have deterministic token-id lookup indices before forward, allowing pinned
   UVA reads, persistent staging, side-stream event prefetch, NUMA-aware host
   allocation and DP shared host tables. OfficialV4-0731 has no Engram layer;
   routed-expert identities are learned inside each layer. The general
   UVA/prefetch offloader is upstream capability, not a proven new C128 speed
   improvement. Expert streaming needs per-layer routing/prefetch/caching and
   PCIe contention engineering. Meanwhile Q PCIe IPC is a small TP all-reduce
   backend; current TP1/DP4 AgRs uses all-gather/reduce-scatter, so toggling
   `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` does not replace those collectives.
   The repository explicitly disables its single-stream IPC workspace when
   `use_ubatching`/DBO is on. A new AgRs implementation and ubatch/lane-safe
   workspaces are required before that mechanism can serve this workload.

## Relevant source anchors

- README §3.1/3.2/4.2: adaptive defaults, SM120 measurement and0731 template.
- `docs/models/deepseek_v41_l20_baseline.md`: exact Q configuration, hashes,
  repeated measurement denominator, correctness tolerances and SM120 limits.
- `docs/features/speculative_decoding/adaptive_verification.md`: cost model,
  survival probabilities, FULL requirement, context calibration.
- `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`: budget kernel,
  graph-padded cost tables, two-slot stale confidences, PP additions.
- `vllm/v1/attention/backends/mla/indexer.py`: SM120 varlen metadata and graph
  capture upper-bound fix; `tests/v1/attention/test_dsv41_indexer_backend.py`
  covers V4 ragged [3,1,0,5], padding, split prefills and unchanged SM90/100.
- `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`: SM120 sparse graph,
  MLA/SWA mixed thresholds and supported kernel specializations.
- `vllm/models/deepseek_v41/common/engram.py`: deterministic lookup staging,
  shared-DP host tables, prefetch thresholds and event ordering.
- `vllm/distributed/device_communicators/flashinfer_pcie_ipc_all_reduce.py`:
  topology autotune, prepared graph buckets, single-stream lifecycle, DBO deny.

No model weights were modified. No GPU was used by this research/implementation
agent. CPU source-contract tests passed; GPU and service acceptance remain with
the parent agent. No task3 score improvement is claimed from external results.

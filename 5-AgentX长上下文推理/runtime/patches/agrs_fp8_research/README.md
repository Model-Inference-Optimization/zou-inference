# FP8-before-AgRs research candidate

Status: CPU contracts, single-GPU native-intrinsic/byte-frontend qualification (M128/512/4096), and real four-rank prepare/AgRs/PrequantExperts/BF16-RS eager plus changed-route Graph qualification passed. Full-model and formal workload gates remain pending; no model performance claim.

The source-rank quantizer directly calls B12X 1.5.1 `quantize_block_fp8_mx`: BF16 input, each independent K32 block becomes 32 E4M3 bytes plus one UE8M0 byte. It uses the same zero/subnormal behavior as the native frontend, not `quantize_rows`. `NaiveDPEP.prepare` dispatches `[M,H]` uint8 and scale extras `[M,H/32]` uint8. Routes and weights keep native dtypes. BF16 combine/reduce-scatter and its implementation remain untouched.

`build_sources.py` hashes the exact native and qualified mapped sources, then emits separately named CUDA DSL kernels, compile cache namespace, and torch custom operator `task3_agrs_fp8::dynamic_launch`. Its FC1 input stages copy prequantized payload/scales directly into the native scratch layout. Its FC2 compute tail and intermediate quantization remain unchanged. The pinned PyTorch custom-op limit is 64 arguments; M is inferred from payload.shape[0].

`entry.run_prequant` uses native `bind` solely to map scratch and validate planned BF16 I/O metadata. The already-owned BF16 output is a metadata carrier; its contents are never read as activations. A dataclass replacement supplies uint8 activations to the independent byte frontend. This does not allocate or reconstruct a BF16 activation tensor and does not dequantize/requantize inputs.

## Semantic gate and tiny fallback

The actual expert `_plan` (including the installed ownership planner) records `implementation` for each exact globally dispatched row count and each expert-map pointer. Prepare obtains the same global row count from DP metadata. Only a preplanned dynamic shape chooses FP8. Unknown and micro shapes call original prepare before source quantization, retaining actual BF16 all-gather. `PrequantExperts.apply` detects BF16 input and delegates to the qualified mapped/v2 class; its micro path therefore retains v2 route buffers and kernel. No quantize/dequantize fallback exists.

This is deliberately conservative: an unanticipated global shape runs BF16 even if it might eventually plan as dynamic. Prewarm exact mixed/global row regimes to cover measured workloads. Warmup compiles the quantizer and byte frontend before CUDA Graph capture, and handles micro regimes through native BF16. Exact global rows must agree on all ranks.

## Installation

Use only the selected task3 nightly Python. Add this directory, `b12x_research`, its `fusion_research`, and the ownership-planner directory to the process module path. Install existing EP v2, ownership planner, and mapped-model overlay first. Then set `TASK3_AGRS_FP8_RESEARCH=1` and call `entry.install()`. Do not modify installed sources or add a competing sitecustomize. The existing early bootstrap remains responsible for backend compatibility and optional asynchronous transport. Byte payload plus scale extras use its native dispatch contract.

Unsupported: LoRA, input router weighting, non-E256 global partition, trellis, external route plans, deterministic output, non-SiLU, non-W4A8-MX. These are excluded by explicit guards; they are not silently converted.

## CPU gate

```
CUDA_VISIBLE_DEVICES="" runtime/venvs/vllm-nightly-be47189f3/bin/python runtime/patches/agrs_fp8_research/verify_cpu_contract.py
```

It imports real generated op schemas with CUDA disabled, asserts payload/scale ABI and unchanged FC2, executes the real nested prepare closure against a fake collective, and verifies micro fallback occurs before quantization. See `cpu-contract.json`.

## Coordinator-scheduled GPU operator gate

No agent should run this during a benchmark or without an idle assigned GPU. The script checks its explicitly assigned physical GPU for active compute processes, never scans GPUs 0-3, and starts no server.

```
CUDA_VISIBLE_DEVICES=5 runtime/venvs/vllm-nightly-be47189f3/bin/python runtime/patches/agrs_fp8_research/gpu_canary.py --run-gpu --gpu 5 --tokens 128 --iterations 5 --results /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_fp8_research/gpu-canary-first
```

Use a new result path for every attempt; preserve failures. After the first compile/numerical pass, repeat with `--tokens 128,512,4096`. Tests include an independent normal-range FP8 payload/scale oracle, exact zero block encoding, native BF16 mapped-MoE comparison, stale scratch, nonlocal and invalid routes, and CUDA Graph input/routing/ownership mutations.

This synthetic single-GPU gate excludes collectives and model execution. It cannot qualify AgRs bandwidth or claim throughput. Follow with four-rank unequal-size dispatch/Graph testing, model numerical gate, and the existing 256-request workload contract before combining with performance candidates.


## Passed real four-rank chain gate

`probe_distributed_fp8.py` uses the actual installed FP8 NaiveDPEP.prepare closure, real GroupCoordinator dispatch and native AgRs manager, actual PrequantExperts.apply, and the unchanged original NaiveDPEP.finalize with BF16 reduce-scatter. Its baseline uses original BF16 prepare plus actual EP v2 apply under the same ownership planner. It contains no hand-written BF16 gather or post-gather input quantization.

Evidence: `results/task3fp8-distributed-attempt1/summary.json` and per-rank JSONL; launcher log is alongside the result directory. Compact summary: `results/distributed-gate-summary.json`. Cases: [32,32,32,32], [128,128,128,128], [3,17,65,0], [0,3,17,65], [1,0,3,0]. All eager checks and changed-route full-chain Graph replays passed on all ranks. Tiny global4 used actual BF16/micro fallback with zero source quantization calls. Highest cross-path relative L2 was 0.01057; lowest cosine was 0.999944. Native repeat variance is also recorded.

Transport byte evidence comes from actual dispatch tensor dtype/shape/numel/itemsize, checked against the logical NCCL operands. Global128 gathered operands are 1,054,720 -> 546,816 bytes per rank; global512 are 4,218,880 -> 2,187,264. These are not physical PCIe wire-byte measurements. Per-rank local quant, AG, expert math, RS event timings and full-chain wall times are included. Event insertion, short samples and cross-rank CPU skew make these timings diagnostic; do not convert them into a model throughput claim.

CPU check (imports no torch):

```
CUDA_VISIBLE_DEVICES="" runtime/venvs/vllm-nightly-be47189f3/bin/python runtime/patches/agrs_fp8_research/probe_distributed_fp8.py --cpu-check
```

Coordinator-controlled executable launch (only after all four allowed GPUs are idle):

```
bash runtime/patches/agrs_fp8_research/run_distributed_fp8.sh /home/zoujiarui/aiinfra/task3/runtime/patches/agrs_fp8_research/results/NEW-RESULT --rounds 5 --warmup 2 --graph-replays 3 --mode both
```

The launcher verifies its fresh isolated result path, port 29865 (override with TASK3_FP8_MASTER_PORT), compute processes on GPUs 4-7, active services/benchmarks, and task3 CPATH before invoking four torchrun workers. No installed runtime files are changed. All four GPUs were checked empty and released after the passed run.

# B12x W4A8 EP research adapter (inactive)

The candidate keeps official DeepSeek-V4-Flash-0731 weights (MXFP4 experts, E8M0 K32 scales; H4096, I2048, E256, top-k6, 43 layers) and uses B12x W4A8 on 64 resident experts per rank. It does not convert to an NVFP4 checkpoint.

## Exact seam

- vLLM 0.32.0 `model_executor/layers/fused_moe/b12x.py` already loads native MXFP4 and runs `quant_mode=w4a8_mx` through the legacy planned API. Current rejection is `_supports_parallel_config` plus `apply(expert_map)`.
- `oracle/mxfp4.py:backend_to_kernel_cls` imports `B12xExperts` lazily. The overlay replaces that module attribute, leaving selection, weight loading, quant config, and NaiveDPEP dispatch/combine intact.
- Only TP1/DP4/EP4, allgather_reducescatter, no EPLB/sequence/context parallel are admitted.
- The existing prepare/finalize sets `defer_input_quant=True` because the inherited `expects_unquantized_inputs` is true. Therefore each rank receives gathered BF16 activations and global top-k routes.
- One Triton kernel maps global IDs via the actual layer expert_map to local IDs. Nonlocal/invalid IDs become -1 and their weights become 0. Local weights are NOT renormalized.
- Kernel weight count, histogram count, task count and expert indexing are local E=64. The existing B12x kernels reject invalid IDs, rather than computing dummy expert 0.
- B12x returns the weighted rank-local partial, already reduced over top-k. NaiveDPEP and TopKWeightAndReduceNoOP retain the existing reduce-scatter; the overlay does not add a collective.
- Mapping output uses aligned caller-owned workspace2 tail: 8 bytes per gathered top-k route. No per-call tensor allocation or CPU synchronization.
- Restricts to W4A8, intermediate width divisible by 128 (official width is 2048), and deterministic_output=False. N64 compact micro internally selects deterministic route-output handling and is intentionally excluded. The deterministic materialized FC2 path skips clearing routed scratch and assumes every route is written, which is not established for missing EP routes.

## Current checks

CPU route semantics, linear/round-robin maps, one-owner-per-route, original weighting, invalid int64 sentinels, zero-local partial, Python syntax: PASS.
Import with CUDA_VISIBLE_DEVICES empty: PASS.
No GPU computation or service start has been performed by this subagent. Parent-run E256 diagnostics are now recorded in [NUMERICAL.md](NUMERICAL.md), including task3/results/b12x-ep-gpu-partials-20261112-a.log. GPU mapping/weights, changed-route graph replay and zero-local assertions passed. At gathered M768, all six single-active-route comparisons were bitwise equal; aggregate EP/full relative L2=0.003658 closely matches masked-global/full=0.003660. Smaller shapes show native atomic/reduction variability and execution-partition effects. This supports a controlled official-model canary, not bitwise or model-accuracy certification. Real DP4 communication, model output, optional MXFP8 transport and speed remain unproven.

## Operator qualification

First run `probe_gpu_equivalence.py --run-gpu` on exactly one free GPU from 4/5/6/7 with the Task3 runtime in PYTHONPATH. It uses synthetic native MXFP4 tensors with official H/I/top-k geometry and E16 for bounded memory. Repeat `--experts 256` for actual E cardinality. Tests compare full-expert W4A8 output against four local partials, poison scratch, change routes under CUDA graph replay, and require exact zero for all-nonlocal tokens. This tests local math, not real multi-GPU communication.

Only after that passes: in the parent-owned task3 sitecustomize, behind `TASK3_ENABLE_B12X_EP_RESEARCH=1`, load `b12x_ep_adapter.py` using importlib and call `install()`. Nothing in this folder autoactivates. Use `--moe-backend b12x`, retain TP1/DP4/EP4 AgRs and the current official model path. Leave the linear backend automatic.

Then require a coherent-output canary, short-cache boundary canary, and C128 warm-cache screening before a 256-request formal run. Record as an interaction study with speculative depth, graph capture size, and batched-token budget; a loss in one combination does not disqualify the kernel.

The performance hypothesis is launch/quantize/route fusion plus SM120-native W4A8 with local expert weight residency. Traffic from AgRs BF16 gather remains. Kernel tile selection sees total gathered routes before filtering, so sparse ownership can overestimate per-local-expert occupancy; measure before tuning that policy.

## Existing startup evidence

Task3 `results/service-runs/20261111T204057Z-tp4-dp1-ep0-b12x-offload96-mbt8192-blk256/service.log`:
- line 61: B12X_MXFP4_MXFP8 selected.
- lines 117-118: NoDPEP + B12xExperts.
- line 215: b12x warmup completed.
- lines 307,322,337: benchmark requested data_parallel_rank 1,2,3 even though DP=1. This is a request-routing failure, not a kernel startup failure.
The repeated FP6 plugin warning only means newer optional FP6 preparation hooks are absent; official MXFP4 does not require FP6.

## Native sentinel/zero-output source evidence

Installed `b12x==1.5.1`:
- moe/fused_moe/_impl.py:1968-2003: external route histogram counts only 0 <= ID < local E.
- moe/_shared/kernels/dynamic.py:3332-3373: atomic output clearing; 3600-3604: route producer checks local ID bounds before enqueue.
- moe/_shared/kernels/tiny_decode.py:235-241: comments explicitly identify nonlocal EP routes and mask them; 529-530 clears intermediate/output.
- moe/_shared/kernels/w4a8_compact_projection.py:469-470: invalid ID bounds.
- moe/_shared/kernels/w4a8_compact_activation.py:82-85: invalid routes do not read uninitialized FC1.
- moe/_shared/kernels/w4a8_phase2.py:836-842: direct-route valid row filtering.
The public `b12x.moe.ep_moe` API only supports W4A16; it cannot directly supply W4A8. The proposed adapter uses the existing fused_moe sentinel contract instead.

## Public sources, pinned 2026-11-12

1. Jacklarmer same-weight/4xSM120 recipe: https://github.com/jacklarmer/deepseek-v4-flash-0731-sm120/tree/d0359b497ea768a3d68f4f3205d9aadd8fbfe861
   README/RESULTS identify official MXFP4+FP8 0731, TP4, DSpark K5, B12x W4A8. TUNING contrasts A16 batch1 and CUTLASS cc64, showing configuration interactions. No ready EP4 adapter was present. Their measured concurrency table stops at 8, so it is not evidence for Task3 C128/124Ki+4Ki/256-request TPS.
   Relevant compatibility findings: keep FP8 KV, block256; old B12x FP8 linear with DSpark causes einsum layout assertion; old B12x sparse MLA lacks DSV4 multigroup prefill specialization. Current Task3 already uses FlashInfer sparse MLA and automatic linear.
2. Infatoshi: https://github.com/Infatoshi/dsv4-flash-2x-rtxpro6000s/tree/c726dc94538b16e8a72e2a76860050b08f0e602e
   Uses a different NVFP4 checkpoint and older stack. Do not import its checkpoint or treat its scores as same-weight comparisons. Its short-KV/mixed-DSpark and paged-cache stride bugs are useful canary cases, but historical no-SM120-DeepGEMM assertions are superseded by Task3's installed runtime.
3. B12x archived repo redirects to https://github.com/local-inference-lab/b12x and reports development moved into FlashInfer.
   FlashInfer main sampled commit: a2936316aa6abc139d90045c7e2f78f6f8b83534.
   Task3 FlashInfer version: 0.7.4.dev20261111. Its embedded B12x and independent b12x1.5.1 are different package namespaces. Keep the installed independent b12x for this first adapter, which Task3 TP4 has already successfully warmed; do not reactivate the disabled alias shim blindly.

## Isolated performance harness

[benchmark_local_ep.py](benchmark_local_ep.py) and [BENCHMARK.md](BENCHMARK.md) provide an operator-only single-GPU sparse E64 compute study. It tunes both native-local-ID and remap-plus-local arms, checks numerical/zero-local/graph behavior before timing, and uses FlashInfer CUPTI with CUDA graph and cold L2. Default gathered M32/192/768/4096 includes the M768 verification example (balanced DP source M192). CPU self-test and syntax pass; GPU timing has not been run. It excludes collectives and must not be reported as distributed MoE latency or service TPS.

# Fused packet FC1 register quantization candidate

This is an isolated task3 source candidate. It does not install a hook, modify active sources, load weights, initialize CUDA during CPU verification, or change an existing service.

The current C128 decode trace contains 344 packet MoE calls per rank at 583–590 us mean. The older Full-I M512 candidate measured only 1.0065x in its synthetic gate. This candidate retains the current single fused FC1/FC2 packet kernel.

FC1 alone changes its N8 accumulator ownership from four interleaved warps to one contiguous N32 block per warp. The existing scalar activation, BF16 rounding, power-of-two UE8M0 scale calculation and E4M3 conversion are retained. Each four-lane quad reduces one row's K32 maximum and writes aligned FP8 words directly from registers. All warp shuffles execute in converged control flow; tail-row and even-lane predicates only guard writes.

For each full M16/N128 intermediate slice this removes 4096 bytes of BF16 shared stores, 4096 bytes of BF16 shared loads, the old one-thread 32-value serial quantization, and one MMA-warp epilogue barrier. The pre-epilogue synchronization protecting reused FC1 staging storage and the final publish barrier remain. FC2's accumulator layout, arithmetic, scheduling and output atomics are untouched. No speedup is claimed before the GPU gate.

Admission is deliberately exact: global M384/M512, H4096, I2048, global E256/local E64, top6, fused M16 W4A8 MX SiLU, int32 or int64 packet IDs, no deterministic/materialized/direct-routing specialization. The implementation fails if planning selects an inactive candidate path. Both original and candidate custom ops coexist with separate compilation caches.

CPU verification passed 252 byte-equivalence cases, every valid_rows value 0–16, store uniqueness/alignment/tail bounds, shuffle convergence, actual kernel constructors and simultaneous original/candidate imports. CUDA was hidden and uninitialized. See cpu-evidence.json and cpu-validation.log.

The GPU gate is not run yet. It first executes 119 actual SM120 QMMA fragment-layout and byte-quantization cases, including every valid_rows value. It then compares the old packet consumer with the candidate at both M384 and M512 and both ID dtypes. Routes cover random, zeros, no local expert, invalid IDs, one hot expert, balanced local experts and exact expert counts 1–33. The gate records expected and observed route counts, M16 physical tiles, FC1 N128 task count and padded rows. It checks guarded scratch/output buffers, live packet changes across CUDA Graph replay, and alternating baseline/candidate timing with CV.

The actual MMA probe is a gate, not existing experimental evidence. End-to-end final BF16 outputs may differ by atomic ordering; the standalone quantization probe requires exact payload and scale bytes. The gate uses synthetic weights, no model or collectives. M384 packet production is not enabled in the current service; qualification here compares against the old packet consumer and does not enable it automatically.

Run CPU verification from task3:

    CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 runtime/venvs/vllm-nightly-be47189f3/bin/python runtime/patches/moe_fp8_packet_regquant_20261114/verify_cpu.py

Only after the chosen allowed GPU is idle, run the command in next-gpu-gate.txt. The harness refuses a busy GPU and never stops a service. A subsequent four-rank distributed packet gate and formal 256-request benchmark are still needed before deployment or throughput claims.

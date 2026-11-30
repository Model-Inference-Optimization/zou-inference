# Full-model FP8 AgRs readiness and profile interpretation

Operator gates passed on 2026-11-12. Root owns integration, service lifecycle and metadata; this branch does not edit those integration files. No additional GPU job is running from this branch.

## What the gates establish

- Exact native B12X source quantization, including zero-block scale0 behavior; normal-range payload and UE8M0 bytes matched an independent oracle bitwise.
- Independent CUDA namespace and explicit uint8 payload/scale ABI compiled and executed for M128/512/4096.
- Real four-rank original/installed NaiveDPEP.prepare, native AgRs manager, real PrequantExperts.apply and unchanged original BF16 finalize/RS passed for global128/global512, uneven and empty local ranks, and global4 micro fallback.
- Full-chain Graph capture/replay with changed input values and routes passed at each tested topology. All four GPUs were released afterward.
- The four-rank baseline is EP v2 with route remapping; the candidate uses fused global-ID routing. This is the requested semantic baseline, but its timing difference includes removal of the remap that the current fused-global full-model incumbent already removed. It does not measure the net gain against that incumbent.

## Graph and dtype switching

The gate is exact expert-map pointer plus global dispatched rows, populated by the actual inherited ownership `_plan`. Metadata sizes come from the same DP chunk-size contract as the AgRs manager. Only a known dynamic plan selects FP8. Unknown and micro rows use the original BF16 prepare before any quantization; BF16 apply delegates to the existing mapped/v2 path. The micro graph was verified to carry no scale extra and no source quantization call.

Python makes the transport dtype decision during eager execution or capture. A captured graph keeps its chosen payload/scale addresses and collective element counts on replay; it does not call the Python gate again. A later eager invocation choosing a different representation does not convert an already-captured graph. The model runner must keep its native invariant that each graph is selected only for its captured padded local/global counts. Different unequal-size topologies must not reuse one capture merely because their global sum agrees.

Both new byte frontend and original BF16 mapped frontend are prewarmed for dynamic shapes. Micro uses native prewarm. SourceQuant compilation must finish before capture. Cache misses during capture are explicit errors. The canary did not exercise vLLM server scheduling or runtime cache eviction, so the first full-model capture remains a separate required gate.

The modular kernel passes the original BF16 hidden-state dtype into `_allocate_buffers`, independent of uint8 `a1q`; B12X problem size reads the logical hidden extent directly. Source inspection confirmed output and workspaces remain BF16-sized, not uint8-sized. The full-model path uses the same convention as the direct apply canary.

`run_prequant` gives native bind the already-owned BF16 output solely for plan/dtype/scratch metadata, then replaces binding.a with the true byte payload for independent execution. No BF16 activation reconstruction occurs. Source hashes fail closed on installed or generated ABI drift.

Layer map tensors and plans must stay stable after warmup. The registration key uses pointers; replacing a map allocation or installing a planner after PrequantExperts construction requires requalification and prewarm. Install EP v2 and ownership planner before global-map and FP8 overlays, then construct model experts. Do not install another planner over the PrequantExperts `_plan` wrapper, because that would bypass gate registration.

## What to extract from the next authorized full-model trace

Compare the same workload, runtime, ownership/global-ID policy, graph sizes and cache state, changing only the explicit FP8 flag. Use existing model acceptance and workload accounting before interpreting speed.

Use CPU custom-op events `task3_agrs_fp8::source_quant` and `task3_agrs_fp8::dynamic_launch`, correlated through profiler external/correlation IDs to their actual GPU kernels. The generated CUDA dynamic class has similar symbol names to native; kernel name substring matching alone cannot distinguish input preparation versus MoE compute. The source quantizer class is SourceQuant. FC2 activation quantization remains intentional native work and must not be counted as duplicate FC1 input quantization.

For cold prefill, hot mixed and steady decode separately, report:

1. SourceQuant GPU kernel count, total/mean/p95 duration, local rows and invocation correlation. It should quantize local rows, never the post-AG global batch.
2. AG actual collective operands, count, GPU durations, exposed critical-path duration and overlap. FP8 adds a scale tensor to the existing payload/weights/ids group: four tensor operands instead of three. Fixed collective latency can outweigh reduced payload on small batches.
3. Dynamic frontend/whole-MoE kernel durations and occupancy-sensitive regime changes. A byte frontend can change register allocation even when FC1/FC2 arithmetic is unchanged. Keep ownership tile regimes aligned.
4. BF16 RS byte operands and total/exposed durations. RS precision and shape should be identical to baseline.
5. Full-step critical path and formal throughput/latency, with CV and actual input token accounting. AG saved GPU time is not additive to throughput if previously overlapped or if extra source quant becomes exposed.

For hidden4096/topk6/int32 routes, activation-plus-scale bytes are 33/64 of BF16 activation bytes. Including unchanged weights/ids, operands per global row are 8,240 -> 4,272 bytes (about 51.85%). This describes tensor operands, not NCCL physical link bytes. Decode is often latency-bound, so halving operands is not a promised halving of AG time.

## Timing limits in current canary

The eager per-stage CUDA event spans contain CPU enqueue gaps because the harness allocates/records events around Python callbacks. Observed source-quant event spans around 0.18 ms must not be quoted as actual kernel durations. Graph wall samples are short (three replays) and rank CPU skew is visible. These numbers diagnose execution and operand changes; they are not a performance acceptance result.

Synthetic atomic repeat relative L2 reached about 0.00961, while cross-path maximum was 0.01057, with cosine >=0.999944. Numerical differences are comparable to the native atomic nondeterminism observed in this harness. Full-model greedy text/quality validation remains separate; the operator tolerance is not permission to waive it.

If source quant is the measured bottleneck, a follow-up can preserve the exact intrinsic while replacing scalar loads/stores with native BF16x32 vector loading and u64 payload stores. Make that a separate source-only variant with the same oracle and chain gates, not an unmeasured concurrent modification during model evaluation.

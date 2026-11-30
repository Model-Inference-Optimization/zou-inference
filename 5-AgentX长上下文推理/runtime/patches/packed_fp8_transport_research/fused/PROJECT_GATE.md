# Fused packet project gate

This candidate keeps the original strict gate, raw failures and repeat diagnostic unchanged. Numerical limits come from the existing task3 FP8 qualification: relative L2 ≤ 0.03 and cosine ≥ 0.999. They are fixed, never widened by measured noise. Exact transport, route ownership and storage checks remain mandatory.

`gpu_chain_project_gate.py` compares the native contiguous producer/consumer and the fused packet path. For each shape/dtype/route/input group, it takes three synchronized self-repeats of both paths and checks all nine cross-path pairs before and after reduce-scatter. Eager and same-stream CUDA Graph runs are repeated separately. It changes source inputs in place, checks explicit rank-order concatenation, one-active routing ownership, zero padding, simultaneous workspace isolation, graph/eager combine storage separation and reverse receiver ordering. Results are copied to CPU immediately after synchronization so later graph writes cannot erase reference evidence.

A successful GPU run emits checks-passed/pending-noise-review, not full model qualification. Review self-noise, cross-noise and centroid evidence before limited admission. Native DBO threads, captured communication overlap, all model shapes and full-model workload are outside this gate.

CPU-only validation:
```sh
cd /home/zoujiarui/aiinfra/task3
PYTHONDONTWRITEBYTECODE=1 runtime/venvs/vllm-nightly-be47189f3/bin/python runtime/patches/packed_fp8_transport_research/fused/verify_project_gate_cpu.py
```

GPU execution must be scheduled by the coordinator after GPU 4–7 are released. Use the same task3 runtime, four torchrun ranks, explicit CUDA_VISIBLE_DEVICES=4,5,6,7, --run-gpu and a fresh --output-dir inside this candidate. The default matrix includes 32/64/96/128 rows per rank, ragged/empty ranks, int32/int64 IDs, random/rotating/rank0-only/one-active routes. GPU mode is never entered by import or --cpu-check.

At H4096/topk6/int32, native fields carry 4272 bytes per source row, packet 4288 (+16 alignment bytes, +0.375%). The fused producer/consumer avoids separate pack/unpack copies. Logical field submissions decrease 4→1; nonuniform DP4 broadcast submissions can decrease 16→4. Existing native NCCL grouping already appears as one AllGather GPU kernel per MoE invocation in our trace. The expected benefit is therefore reduced submission/small-message protocol overhead, not four times fewer GPU kernels. No speedup has yet been measured for this fused path.

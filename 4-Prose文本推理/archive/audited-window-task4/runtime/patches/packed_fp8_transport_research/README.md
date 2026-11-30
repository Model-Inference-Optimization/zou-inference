# Packed FP8 activation transport candidate

Only this new directory was written. The active worker, installed vLLM and
existing async/FP8 patches are unchanged.

The pinned native AgRs dispatch sends four tensors: byte FP8 payload, FP32
top-k weights, int32/int64 expert IDs, and byte UE8M0 scales. NCCL grouping
submits four collectives; on nonuniform DP4 each becomes four broadcasts.
This candidate copies their exact bits into one aligned per-row byte packet,
calls the original native all_gatherv once, and unpacks to ordinary contiguous
tensors. BF16 RS, source quantization, MoE math and async receipt dependencies
are unchanged. It does not reinterpret weights/IDs numerically.

The added cost is one pack and one unpack GPU kernel, temporary packed
input/output storage, and small alignment padding. For H4096/topk6/int32,
native operands are 4272 bytes/row and the packet is 4288 bytes/row
(+16 bytes, 0.375%). Four AG calls become one, or sixteen rank broadcasts
become four for nonuniform DP4. These are API counts, not measured physical
PCIe bytes or a claimed speedup.

CPU evidence includes execution of the actual Triton kernels under the CPU
interpreter, plus the actual dispatch hook with a CPU rank-order reference.
All five tests pass without CUDA initialization. GPU and full-model performance
remain unmeasured. No existing 280-case MoE qualification was repeated.

For a new selected worker only, after the FP8 pipeline is configured:
set TASK3_PACKED_FP8_AG=1 and call packed_fp8_transport_research.install().
The patches parent must be on PYTHONPATH. Imports alone install nothing.
Captured paths and non-FP8/malformed-layout inputs use the native dispatch.

The optional gpu_canary.py validates only this new transport using real
AgRs/NCCL and the original async Receipt, with two pending dispatches received
in reverse order. It tests equal/unequal DP sizes including zero rank, both
expert-ID widths, and an independent deterministic bit oracle. It reports
transport-only CUDA times including pack/unpack, never model token/s.
No GPU run was performed by the authoring subtask. The coordinator must choose
an idle GPU4–7 window before torchrun; the canary never stops a service.

CPU commands use the selected nightly Python:
- CUDA_VISIBLE_DEVICES='' TRITON_INTERPRET=1 python verify_cpu.py
- CUDA_VISIBLE_DEVICES='' python gpu_canary.py --cpu-check

For coordinated GPU execution, unset TRITON_INTERPRET and use CUDA_VISIBLE_DEVICES=4,5,6,7
with torch.distributed.run --nproc-per-node=4, gpu_canary.py --run-gpu and a new
--output-dir under this candidate. Original-source hashes and test source
hashes are retained in the evidence.

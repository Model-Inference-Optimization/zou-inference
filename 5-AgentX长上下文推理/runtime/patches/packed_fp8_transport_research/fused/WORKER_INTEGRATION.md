# Fresh-worker fused packet integration

This is staged research code, not a claimed GPU or service-qualified backend.
The active service, its startup source, installed vLLM and existing entries are
unchanged. `worker_bootstrap.install()` is inert unless
`TASK3_PACKED_FP8_FUSED=1` is selected explicitly in the new worker environment.

After the existing FP8 entry **and** `fp8_async_bridge.install()`, before model
load, import under this exact canonical package name (the RPC uses it too):

```python
sys.path.insert(0, "/home/zoujiarui/aiinfra/task3/runtime/patches")
from packed_fp8_transport_research.fused import worker_bootstrap
worker_bootstrap.install()
```

Use a fresh task3 launch snapshot; do not insert this into a live worker. Retain
all original FP8/EP selectors. Additional settings:

```text
TASK3_PACKED_FP8_FUSED=1
TASK3_PACKED_FP8_FUSED_ROWS=128,512
--worker-extension-cls packed_fp8_transport_research.fused.worker_extension.Task3PacketBudgetWorkerExtension
```

The composed extension inherits the original continuous verification-budget
initialization and adds read-only `task3_packet_status`. Keep the original
`spec_budget_research` PYTHONPATH entry so `continuous_budget_nightly` resolves.
No DBO requirement is imposed. Packet mode currently refuses graph-overlap
transport, which the independent packet gate does not exercise.

Global MoE rows128/512 correspond to the current DP4 draft/target decode shapes.
Unknown shapes, materialized mixed-prefill shapes and micro plans take the
original prepare path before packet quantization. Source quantization, exact
route metadata and zero-copy gathered packet fields use the same implementations
as the isolated four-rank gate. The new expert class precompiles packet producer
and consumer in `warmup_launches` before graph capture. The existing BF16 return
path, combine allocation and per-lane/eager/capture storage are unchanged.

There is deliberately no runtime enable/disable RPC: CUDA Graphs retain the
operations selected during capture. A Python flag change would misleadingly
report a new configuration while replaying the old graph. Fresh workers are the
A/B boundary. RPC counters count Python eager/capture construction, not replays;
use traces to prove actual replay dispatch.

CPU checks: `verify_worker_bootstrap_cpu.py` passes6 tests covering inert imports,
default-off, shape/fallback-before-quantization, eager receipt ownership,
capture-without-external-events and unsupported router semantics. These are not
GPU math, complete-model, graph replay or throughput evidence. The independent
`gpu_chain_project_gate.py` remains the first GPU gate. Review its native-self,
candidate-self and cross-path noise before attempting a service canary.

Performance limit: this candidate replaces4 logical field collectives with1
packet submission. The current trace already coalesces those fields into1 NCCL
AllGather kernel per MoE invocation. No reduction in physical kernel count or
wire payload is promised; int32 packet adds16B per4272B row (0.375%). The purpose
is reduced per-field protocol/submission overhead and avoiding old separate
pack/unpack kernels, not a4x AG speedup. Fresh decode rank0 AG occupies30.88ms of
491.14ms (6.29%); fresh mixed rank0 AG1.172s of11.69s (10.03%). Even eliminating
all AG is only a phase-local upper bound, not an end-to-end measured gain.

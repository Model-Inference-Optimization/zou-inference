# Gather capacity candidate

Install in a fresh worker only, after the reviewed `workspace_reuse_20261114.moe_gather.install` and before the first lease:

```python
from gather_capacity_20261114.overlay import install
install(max_cached_bytes=1024**3)
```

The installer replaces only the empty pool object in the existing gather scope implementation. Its full `MoERunner` consumer scope, output alias rejection, CUDA Graph fallback and transport selection remain unchanged. The prior source files are not edited.

Capacity is computed from actual requested bytes and rounded to quarter-octave bins. Best fit reuses a storage slot across tensor shapes, call roles and producer streams; active leases cannot alias. Domains continue to separate ubatch, workspace lane, communicator, dtype and device. Every CUDA release records the final consumer event, including same-stream cases, so a future different producer must wait. Budget eviction queries completion without host synchronization and never evicts active or unfinished consumers.

CPU evidence is in `cpu-evidence.json`. It covers actual Torch CPU tensors, shape/role sharing, simultaneous lease isolation, owner isolation, bounded eviction and the event protocol. The scaled-width allocation replay reduced fallback from 832 to 0 at an equal 8 MiB budget; these are allocator diagnostics, not a GPU or model throughput claim.

Root GPU command, only when it owns an idle GPU4-7 window:

```bash
CUDA_VISIBLE_DEVICES=4,5,6,7 PYTHONPATH=/home/zoujiarui/aiinfra/task3/runtime/patches \
  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/torchrun \
  --standalone --nproc-per-node=4 \
  /home/zoujiarui/aiinfra/task3/runtime/patches/gather_capacity_20261114/probe_gpu.py \
  --run-gpu --output /home/zoujiarui/aiinfra/task3/results/gather-capacity-gpu-UNIQUE
```

This probe uses NCCL broadcast/allgather as its variable-row transport and exercises exact gather outputs, consumer outputs retained across later reuse, two scope owners and cross-stream fences. It does not qualify the full model by itself. No GPU test or service action has been executed by this agent.

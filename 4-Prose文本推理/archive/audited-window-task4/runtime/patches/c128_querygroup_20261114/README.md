# C128 query groups — unpromoted candidate

`kernel.py` replaces the C128 text-prefill attention calculation with one
Triton CTA for four query rows and sixteen heads. Its 64-row matrix reads a
shared SWA-window union and the C128 compressed-key prefix directly through
page tables. Every query retains its own SWA bounds, compressed-prefix end,
validity mask, softmax denominator and sink. Output includes all 512 V lanes.
No C4 sparse-index sharing is assumed. Each query group stays inside one request.

The current source uses 32 head rows per CTA and repeats its KV gather for every
query. The candidate's 64-row CTA can approximately halve packed-KV loads and
CTA count at full query groups, and removes C128 per-token global-index
materialization. This is a traffic argument, not a measured speedup. BF16 PV
uses different arithmetic from stock FP8 PV; tensor-core throughput, 96 KiB
shared-memory occupancy and register pressure can offset the traffic saving.

## Evidence and CPU checks

- Fresh mixed trace `results/20261113T220939Z-profile-hot-c128-27618cb7` rank 0:
  masked C128 dual attention 1553.89 ms / 400 calls; C4 FullTile attention
  983.74 ms / 336 calls; indexer logits 1077.85 ms / 504 calls. These kernel
  sums are diagnostic, not formal throughput measurements.
- `sparse_mla.py` builds C128 local indices `[0,...,(position+1)//128-1]`.
- `sparse_swa.py` defines each text window as
  `[max(position-window+1,0,replay_start), position+1)`.
- `cpu-contract.json`: 5624 combinations prove grouped union/masks reproduce
  independent native key lists, including prefix boundaries, page boundaries,
  replay, invalid rows, partial groups, request boundaries, sinks and V rope lanes.
- `offline-compile.json`: explicit SM120 compile with CUDA hidden, 98304 bytes
  shared memory, no GPU launches. `compile_cpu.py` reproduces this CPU compile.

## GPU gate (not executed by this author)

Use the task3 runtime and run only after the scheduler has made GPUs 4–7 free.
`gate_gpu.py` refuses to start if any of those devices has a compute process.
It never signals a service. The output path must not exist.

```sh
cd /home/zoujiarui/aiinfra/task3
CUDA_VISIBLE_DEVICES=4 \
PYTHONPATH="$PWD/runtime/site-packages" \
TRITON_CACHE_DIR="$PWD/runtime/patches/c128_querygroup_20261114/gpu_gate_cache" \
timeout 240 runtime/venvs/vllm-nightly-be47189f3/bin/python \
  runtime/patches/c128_querygroup_20261114/gate_gpu.py \
  --allow-gpu-run --rows 129,1024,4096 --repeats 5 \
  --output results/c128-querygroup-gate-20261114.json
```

The gate compares the current masked-dual FlashInfer operator, this candidate,
and an independent FP32 dense oracle. It includes mixed decode/prefill offsets,
random physical-page permutation, two independent requests, 128 boundaries,
SWA replay, invalid rows, short contexts, partial query groups, sink and 512 V
lanes, output sentinels, base-2 LSE, and graph replay with changed Q. Timing is
reported alongside correctness; passing correctness does not imply a speedup.

## Fresh-worker integration after passing the gate

Add `runtime/patches` to Python path and call:

```python
from c128_querygroup_20261114.integration import install
install()
```

This only wraps `_forward_prefill`. It does not change `_forward_sparse_impl`,
so the nonadaptive-varlen compatibility check remains intact. Install after the
FullTile wrapper so its original prefill method is the fallback for C4, SWA-only,
unsupported shapes, or image visibility. Existing metadata is reused across
C128 layers; a small per-request query-group table is constructed once per
forward metadata object. No shared startup hook or installed package was edited.

A full 256-request matched C128 run must still measure TTFT plus decode tail and
satisfy the unchanged workload contract before this can be accepted.

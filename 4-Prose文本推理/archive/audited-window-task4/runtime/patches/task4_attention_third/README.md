# Inactive attention third: parallel footer gather

This is incremental over validated frozen task4_attention_second. Both the
root-only GPU gate and offline compiler compare second vs third, so nativePV
savings are not counted twice. The third source is independently copied from
read-only upstream and includes the already validated nativePV edit.

DSV4/H64/BF16-QK/MG2/dual kernels already launch128 IO threads for64 payload
entries. Original lower64 threads synchronously load/store8B scale footers
before each issues448B async bulk copy. Upper64 are unused for these gathers.
Third uses lower64 for payload/address and upper64 for footer scales, with
both halves mapping the identical candidate via gather_tid=io_tid&63. The
existing128-writer +256-reader StoreHandoff publishes every scale/address
store; BulkReady separately waits payload completion; KvFree retires readers
before either half can reuse a slot. No new shared bytes/barriers/threads and
no index-policy/arithmetic change. Original shared atomics remain.

CPU tests include17,280 main/extra/page/tail/hole footer-address cases, producer
ownership, private source pins and the inherited28,672 PV byte mappings.
Offline sm_120a compilation passed:168 registers,8 barriers,zero spills for
both H64 paths, unchanged from second. H32 control SASS is identical.
Static instruction lines fulltile2952->2872,masked3040->2952. Duplicated index
loads, extra address arithmetic and independent-warp scheduling may outweigh
load overlap; performance must be measured on GPU.

No GPU operation/module load or service action was performed by this agent.
Sources are private, inactive and have no install hook. gate_gpu.py defaults
to a CPU plan; only root may schedule--execute on one unused physicalGPU4–7.
Default gate compares exact bytes/guards/history/graph behavior in12 cases,
then alternating AB/BA timings. Busy refusal is preflight, not a lock.

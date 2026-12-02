# Native deterministic EP + two DBO + MoE streams

Fresh diagnostic worker, local source only. It does not inherit or relax an old
noDBO initializer. It explicitly checks TP1/DP4/EP4/twoDBO, K5,8576local rows,
32sequences, official0731/320K, native graph decode and physical0–3. It reuses
source-pinned public integration functions from exact nativeEPV2 package and
GPU-qualified deterministic registerFC1, plus new explicit DBO selector setup.
No venv/task3/model/installed source files are changed.

Stage exact W/ep-native-dbo-v5 where W is
/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130.
Dependencies are existing immutable W/ep-native-deterministic-v2,
ep-canonical-topk, ep-stable-cutoff-v2, ep-stable-decode-v1,
stable-cutoff-primitive-v2, ep-deterministic-regquant-v1 and ep-moe-stream-v1.
Manifests/source/native hashes verified; all actual GPU receipts remain mandatory.

Install order:

1. Exact512MiB attention workspace, existing indexer cap/transient headroom;
2. Original deterministic native local-remap/groupedM128/fullrouteclear/fixedsum;
3. GPU-qualified registerFC1 with its actual extended receipt;
4. Reviewed `agrs.py`, `aligned.py`, `zero_query.py` source copied byte-identically
   into fresh namespace, retaining own receiver waits, persistent combine storage
   per native ubatch/lane and graph/eager domains. Main attention/topk/compressor
   remains original stream. Aligned DBO stages per-lane positions and slots.
5. Fresh selectors installer expressly accepting DBO, requiring exact original
   native prefill/decode origins and original passed prefill/decode receipt
   validators. Calls each native selector once, then the identical passed repair
   JIT (including81920decode), with8private preallocated stream slots for each
   mode, guarded scratch/sticky counters, zero starts and explicit once-only
   post-ready validation boundary. No existing noDBO selector installer is
   patched, inherited or called with falsified configuration.
6. Original target full-vocabulary probe (disarmed) and MoE stream overlay.
   MoE scopes temporary ctx.compute/current ownership and record_stream/event
   lifetime logic remain as independently reviewed. Actual V3 admission receipt
   and callback source identity are required. Original native apply/prepare/
   finalize/receiver waits stay intact.

Memoryutil0.82 is explicit new profile headroom for two full deterministic route
buffers plus other scratch. Native fullroute34304×6×4096BF16 is1.57GiB/lane;
capacity for2lanes route-only3.14GiB/GPU. Actual profiling/capture must fit; never
claim previous memory profile proves this. K5/profile/bench/cache settings from
stable decode builder remain unchanged; no old packet or FP8 source payload path.
This is a minimal native transport candidate, not a claim to restore old1632.

Build using actual receipts (root reads/hashes unchanged real files):

```bash
python3 -B /W/ep-native-dbo-v5/build_config.py \
 --run-id agentx-2000-epdet-native-dbo-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --output /W/configs/agentx-2000-epdet-native-dbo-UNIQUE.json
```

Root can stage source and inspect default-inert launch/config. Explicit launch
uses exact reviewed parent launcher with only builder and full source locks bound
to this child; same empty-GPU0–3 requirement, owner identity, new-session PID/
startticks/log/source/config receipt and no stop/reset/signal behavior:

```bash
python3 -B /W/ep-native-dbo-v5/launch.py --run \
 --config /W/configs/agentx-2000-epdet-native-dbo-UNIQUE.json
```

After service READY and before any request, bounded controller starts its once
validation boundary, exports actual statuses from all4ranks using separate files,
runs original target fixture twice (128/4097/65536/prose257), compares original
full129280-logit vectors with unchanged .03/.999, then two4request mixed output
rounds of128tokens, ignoreEOS,zero cache, same prompt/tokenIDs/seed. All outputs
must match; actual eager/moved expert calls must advance. Raw request/status/
logits/failures retained. This is16requests total, not a formal benchmark:

```bash
python3 -B /W/ep-native-dbo-v5/run_gate.py --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-native-dbo-UNIQUE \
 --fixture /W/configs/k6-quality-prompts-20261130T1014.json
```

RPC `task4_native_dbo_status("D/dbo-status-LABEL")` always writes allfour actual
rank selector/MoE/FC1/probe statuses even if API displays only FIRST result.
`task4_native_dbo_begin_validation` must run once afterready/beforeANYrequest;
startup sticky status retained, only diagnostic counters cleared once. Every
poststage requires stickyerror0/guards/noPython failures. Original provider
`epdiag_status` target+draft plan evidence remains available.

Root watchdog must supervise readiness/controller because native DBO exception
can park a peer. No autonomous service stop is provided. Successful bounded gate
still requires original1024output/prefix/cold/warm/uneven/zeroquery/history/model
quality and actual native DBO profiling before formal measurement. No model-GPU
qualification or throughput gain is claimed from local preparation.

Six CPU tests passed; default launch/controller print no execution/no network/no
GPU. No live/server/process/network/GPU action was performed in development.

# Packet and FP8 transport with native deterministic DBO

Fresh service child of exact `ep-native-dbo-v5`, staged at:

`/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-packet-dbo-v4`

The existing four-rank packet operator gate passed both eager and expanded live operator graphs. This child embeds its exact packet and separate FP8 consumers unchanged. It keeps the native deterministic EP parent as the BF16 semantic fallback, including native local route remap, full M×6 BF16 route clear and one fixed-order output sum. Packet and FP8 consumers retain their own qualified full-route clear and exactly one fixed sum. All math uses the exact passed deterministic FC1 `e15802e...`, including the native parent. No installed file, old package, task3, model weight, current service, repository or GPU is modified by package preparation.

The explicit fresh worker installs:

1. The exact V5 startup config compatibility extension before any vLLM import, with current config source SHA and one source anchor; only this TP1/DP4/EP4/twoDBO/noEPLB/CUDA worker is admitted.
2. Native deterministic EP plus qualified FC1 register factory, existing 512MiB attention workspace and reserve/indexer capacity.
3. Byte-identical nativeDBO async AgRs, aligned input, zero-query and stable prefill/decode selector sources. BF16 finalize, pending receiver waits and persistent combine storage remain unchanged per native ubatch/lane and graph/eager domain.
4. New coherent `prepare`, `prepare_async` and `PacketDBOExperts` bindings before model loading. Only exact warmed deterministic plans dispatch FP8; unknown rows use original BF16 prepare/apply. Common global rows128/192/256/384/512 send one fused quantized byte packet. Other known dynamic rows send contiguous source MXFP8 payload plus UE8M0 scale field. The actual expert method detects strided packet storage, validates its shared layout and invokes the matching exact consumer. No copied packet routing fields or weakened source guards.

The first service uses the native DBO compute stream. The MoE stream overlay is explicitly disabled: its previous frontend admission receipt does not prove packet frontend residency. Both native ubatches share the original compute stream, so two persistent expert grids do not run concurrently. Communication still uses the exact nativeDBO asynchronous stream and callbacks. This changes communication payload and launch composition without adding an unqualified compute-stream change.

Model0731 weights/path, K5 target/draft, maxcontext327680,32sequences,8576local scheduling rows, DBOthreshold256 and memoryutil0.82 come from nativeDBOv3. Same original runner/profile/bench1200s stays unchanged. Memory profiling must actually fit full route scratch: global34304×6×4096 BF16 is1.57GiB per lane,3.14GiB for two lanes before other scratch. No previous memory profile is reused as evidence.

CPU checks:

```bash
python3 -B test_cpu.py -v
python3 -B launch.py
python3 -B run_gate.py
```

Seven CPU checks pass, including exact consumer/finalization source copies, async receiver wait/keepalive preservation, unknown-plan fallback and V5 config startup. Default launch and controller perform no requests, GPU access or process actions.

Build the actual configuration using unchanged real receipts:

```bash
python3 -B /W/ep-packet-dbo-v4/build_config.py \
  --run-id agentx-2000-epdet-packet-dbo-UNIQUE \
  --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
  --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
  --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
  --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
  --packet-gate /home/zoujiarui/aiinfra/task4/results/ep-packet-gate-v1-graph-20261130T1448/summary.json \
  --output /W/configs/agentx-2000-epdet-packet-dbo-UNIQUE.json
```

The admission receipt is retained only as an exact parent-builder source input; this child does not install or claim that compute overlay. Packet receipt validator requires all four actual ranks, all six expanded counts/dtype cases, both lanes, three eager and three live graph A/B/A stages, route/partial/BF16RS metrics at original .03/.999 and actual deterministic FC1 compile witnesses. Full model remains unqualified.

Root-owned launch only after its current GPU0–3 work is separately drained:

```bash
python3 -B /W/ep-packet-dbo-v4/launch.py --run \
  --config /W/configs/agentx-2000-epdet-packet-dbo-UNIQUE.json
```

Launch retains exact reviewed emptyGPU0–3 check, account check, new-session PID/startticks receipt, source/config locks and service log. It stops/resets nothing and addresses no GPU4–7. Source/receipt/runtime/compile errors fail with original logs retained.

After READY, before any request, root runs the bounded controller:

```bash
python3 -B /W/ep-packet-dbo-v4/run_gate.py --run \
  --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-packet-dbo-UNIQUE \
  --fixture /W/configs/k6-quality-prompts-20261130T1014.json
```

It retains the original8 full-vocabulary target requests plus8 mixed full128-token requests, zero cached tokens, exact output repetition and .03/.999 numerical limits. Allfour rank sticky selector guards/statuses and actual deterministic packet/FP8 compile witnesses must pass. SourceFP8 eager expert and async prepare counters must advance after the postREADY boundary; no claim based only on warmup. Packet paths are warmed and operator-proven; actual C64 decode dispatch must be observed in the unchanged short benchmark before claiming packet usage/performance. Source counters do not count graph replays.

Root watchdog supervises READY and request deadlines because a failed native DBO peer may remain parked. No automatic service stop is provided. This bounded gate does not replace original1024token/prefix/cold/warm/uneven/zeroquery/cache/history/full model checks or a repeated official1200s score. Preserve every failure, do not relax thresholds, and do not mark this child formal-eligible from operator results alone.

NativeDBOv5 fixes the root-observed DeepGEMM schedule metadata mismatch by explicitly setting `VLLM_DBO_COMM_SMS=0`, matching the previous best profile. The builder and worker require this value; schedule metadata and launched SM count now share full physical SM geometry. This child preserves that root-confirmed fix without changing metadata assertions or installed sources. Actual service warmup and quality remain pending.

Controller V4 fixes the root-observed `pool.submit(item)` error by submitting the callable explicitly as `pool.submit(submit,item)`. A regression test runs the actual `output_round` with a real ThreadPoolExecutor and mocks only HTTP; it verifies all4requests execute, original128token/zero-cache/seed/usage rules remain and raw records are written. Service math, kernel sources, transport and scheduling are unchanged from packetV3. Old controller failures remain immutable; V4 is a new package/service identity.

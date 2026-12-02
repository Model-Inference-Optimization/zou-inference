# Fixed-row packet/source-FP8, GPU4567, source-only preparation

This is a narrow independent candidate, never a measured improvement. Ragged and native PV stay OFF. Parent is the exact current GPU4567 native no-ragged/cache config. Its native MoE streams/cap, receiver waits, deterministic full-route FC1/fixedsum, tiled prefill/decode, cache/router/scheduler and K5/8576/32 settings remain. The fresh worker calls that parent once, then installs packet preparation/expert consumers before model load. Existing source and venv files are unchanged.

The old local packet-no-ragged/coreV2/tiled package chain is absent on server. This candidate uses present packet-dbo-v4 sources and current native parent instead. `dispatch-ancestor.py.txt`, `packet-source-ancestry.json`, `operator-source-transforms.json`, `quality-source-transforms.json`, `device-sources.json` and package manifest record original/executed identities. The 8 original/executed physical-device transforms are preserved; compatibility additionally recognizes the real new worker. Historical GPU0123 receipts remain historical inputs, never rewritten as GPU4567 qualification.

## Admission

Global rows are immutable `[128,166,192,256,384,512]`. Five packet-layout rows use packet bytes; row166 uses separate source-FP8. All other rows always use native BF16 even after `_plan` sees that shape. Every loaded expert owner constructs deterministic dynamic grouped128 plans for those six rows after weights load and before capture. This does not compile kernels in prepare. Exact E64/H4096/I2048, topk6, expert-map ownership, output weighting/noLoRA/quantization, deterministic/full-route/fixedsum and native fallback checks remain. Shared map owners are each planned. Missing ownership/readiness fails; it cannot select a different collective dtype. Per-map/global-row/defer-mode selection stays fixed and is reported. All-rank admission fingerprints are checked by model gate.

This deliberately bounded admission may recover only part of historic packet/source-FP8 performance. Do not widen rows without expanding the fresh operator/model gates. No unseen-shape history admission is retained.

## Root execution, serialized with GPU4567 workload

Preparation does not allocate GPU, start services, issue HTTP/model/bench requests, signal processes or mount storage. Root must drain/switch the current service itself with exact PID/start/owner/GPU checks. Default launch/operator/quality invocations are inert.

1. After all physical GPU4567 memory is free, run the synthetic operator gate:

`python3 -B /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/run_operator.py --run --output /home/zoujiarui/aiinfra/task4/results/packet4567-operator-UNIQUE`

This executes the source-pinned new GPU4567 four-rank gate for `0,7,31,128;32,32,32,32;48,48,48,48;64,64,64,64;96,96,96,96;128,128,128,128`, int32/int64, both private lanes, A/B/A eager and live operator graphs, route/partial/BF16 RS, `.03/.999`, raw failure preservation. No model checkpoint is loaded. Candidate startup refuses any receipt outside this exact matrix and new manifest/GPU identity.

2. Build a fresh config (choose current reviewed native parent, a new run and passed new receipt):

`python3 -B /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/build.py --parent /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/configs/agentx-c64-native4567-20261202-01.json --run-id agentx-2000-packet4567-UNIQUE --operator-gate /home/zoujiarui/aiinfra/task4/results/packet4567-operator-UNIQUE/summary.json --output /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/configs/agentx-2000-packet4567-UNIQUE.json`

3. Root initializes a fresh original 384GiB guarded own tmpfs for that run using its existing mount workflow. Do not reuse another run owner; launcher requires actual config hash/mount identity. Then `python3 -B /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/launch.py --run --config /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/configs/agentx-2000-packet4567-UNIQUE.json`. Launcher checks exact rebuild, receipt/source pins, zero memory only on4567, free18131, new results and owner. It never stops another service.

4. After READY: `python3 -B /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet/quality/run_quality.py --run --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-packet4567-UNIQUE`. This preserves current quality requests/numeric thresholds/sticky evidence and adds owner/fingerprint/first-repeat path checks plus actual all-rank packet and separate-FP8 prepare/expert growth. If global166 is absent from actual model execution, the gate FAILS for missing coverage; the synthetic gate alone does not qualify model source-FP8. All partial evidence remains. Never reset validation on the same service.

`PACKET=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/packet`, `NEW=PACKET/..`. Shell examples above use these textual substitutions. Use full paths when executing.

## Remaining qualification

No operator/model pass is claimed. The model quality controller retains its scope: target full-vocab against stable1400 and full128 mixed/balanced stable1715 token identity, actual all4/bothlane native streams/cap, SharedFS16 full32 crossrank output, tiled/sticky sources. It explicitly does not qualify long1024 output identity or balanced full target logits. These require root completion before formal eligibility; no formal job is enabled here. Current 1200s profile/runner/seed/output accounting is unchanged, with no duration override. Packet is a narrow screening candidate only until all required gates pass.

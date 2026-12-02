# Native PV on corrected nativeDBOv5

Fresh isolated candidate, stage `W/ep-native-pv-v1`, where
`W=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130`.
GPU scheduling remains root-owned; only physical0–3. No ancestor/installed edits,
no signal/reset/stop actions, no GPU4–7 operation. GPU4 appears only as the device
recorded in the historical20261121 standalone gate; this package never uses it.

This child adds the existing original native sparse-MLA PV loader before the
corrected nativeDBOv5 initializer. The parent initializer runs once, with exact
parent identity restored in `finally`. Stable prefill/decode selectors, EP,
FC1, AgRs, native2DBO, aligned staging, zeroquery, MoE stream runtime and all
model/engine knobs remain parent-defined. No ragged/tiled combination here.

Original loader is `task4/runtime/patches/task4_attention_second/serving.py`
(SHA db39f20e6472c00300e683073e64db7ccf7878c08f6993198a5f1223ab79eab6).
It replaces the native sparseMLA JIT factory's single prefill dispatcher with
the original candidate and refuses an already-loaded module. It is imported
directly; candidate kernels and loader are not copied/reimplemented. Parent
manifest45924be9..., original PV manifest1246d9a..., all63candidate/81upstream
sources, original loader/integration, native `jit/mla.py` and `_execution.py`
are hash-locked. Early config hook scopes only to this worker and requires
the existing TP1/DP4/EP/twoDBO/CUDA guards plus `VLLM_DBO_COMM_SMS=0`.

Original receipt:
`/home/zoujiarui/aiinfra/task4/results/attention-native-load-screen-20261121T080326Z/gate.json`.
SHA256 `655809cb7c975629c1e9a65423a4be8807f10dfbbaac69f56b38838719d9c677`.
Exact12cases: C4fulltile and C128masked, rows64/129/1024/4288,
boundary and nosink cases. Each has eager, changedquery, replacedKV and3changed
input graph replays, output/LSE byte-equal, guards, finiteoutput, noNaN-LSE,
emptyrowzero and historyisolation. New validator checks every condition and
module/source equality. This is standalone kernel evidence, not model or
formal performance qualification.

Build/check/launch (replace `UNIQUE` with a fresh generation):

```bash
python3 -B "$W/ep-native-pv-v1/build_config.py" \
 --run-id agentx-2000-epdet-native-pv-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --output "$W/configs/agentx-2000-epdet-native-pv-UNIQUE.json"
python3 -B "$W/ep-native-pv-v1/config_check.py" --cpu-config-check \
 --config "$W/configs/agentx-2000-epdet-native-pv-UNIQUE.json" \
 --output "$W/configs/agentx-2000-epdet-native-pv-UNIQUE.cpu-check.json"
python3 -B "$W/ep-native-pv-v1/launch.py" --run \
 --config "$W/configs/agentx-2000-epdet-native-pv-UNIQUE.json"
```

Launcher delegates source-locked parent launcher and adds exact PV locks.
Emptyphysical0123/ownaccount/newsession/PIDstart/logsource controls remain.
Default launcher/check/gate are inert. Runtime init marker can say
`module_loaded=false` because it occurs before profiling. After READY the
bounded gate requires actual moduleloaded=true and factorycalls>0 on all ranks.

```bash
python3 -B "$W/ep-native-pv-v1/run_gate.py" --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-native-pv-UNIQUE \
 --fixture "$W/configs/k6-quality-prompts-20261130T1014.json"
```

Original native target8/output128×8/fullvocab .03/.999/cache0/alltoken-ID repeat
gate remains. Adaptations are only exact worker/sourceoptin identity and the
known single `pool.submit(item)`→`pool.submit(submit,item)` bugfix. Every stage
checks all4 actual module name, original gate SHA, loadedfactory, nonzero calls,
rank/generation and shared factory object identity. Worker exports original
parent status plus `native_pv`, and offers read-only
`task4_attention_native_status` RPC. Its function ID is only process-local
activation evidence; it must stay stable within each rank across the gate.
No forward hook or mathematical wrapper is installed for activation counting.

Bounded pass remains formalqualified=false. Root still must compare with the
stopped stable1400 reference and run original extended output24/cache12/full1024
and unchanged formal AgentX C64/1200s benchmark. All raw parent/child failures
are retained. No speedup is claimed by this source package.

9CPUtests passed: original12case deep validator/rejection controls,63source
hashes, actual worker order/parentonce/failure identity restoration, actual
runtime factory/load-state ownership with stub module leaves, exact builder
argv delta, allrank activation rejection, early identity/namespace collision,
original controller exact adaptation and syntax. No torch/vLLM/CUDA imports or
network/server/process actions were performed for this package.

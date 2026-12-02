# Native ragged DBO with MoE stream overlap

Fresh child of exact nativeDBO V5; stage `W/ep-native-ragged-v1`. Parent manifest
45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec.
GPU/model qualification remains pending. No ancestor or installed source edits.

This restores the previous working ragged mechanism on the corrected deterministic
native provider, FC1, stable selectors and MoE-stream path. It uses the already
existing native 7×4 CPU DP agreement, changing one exact native split branch.
All-rank allow votes remain mandatory. Counts are split independently with their
actual floor/remainder; each rank executes only its real rows. No extra collective
or inter-rank maximum padding is introduced. The old policy's160 decode bound is
changed to192 using the same exact change present in the previously tested K5
profile. Zero/single-token ranks and max≤192 use native unsplit/graph fallback.

There is one coherent consensus branch, not stacked mixed/ragged replacements:
old mixed consensus's padded-density predicate is superseded by real ragged
counts as it was in the old profile. This package does not install the K4 graph
or packet modules, and it keeps the V5 native deterministic provider/math.

Installation order matters. Parent init first installs its exact aligned prepare
and aligned launch methods plus async AgRs/selectors/FC1/MoE streams. This child
verifies those actual functions/globals, then wraps the aligned prepare once to
carry transient lane counts. `_make_forward_contexts` is replaced only to pass
real four-rank lane counts into native DPMetadata. Aligned positions/slot copying,
original `_slice_input_batch`, request FIFO/qsl/seq-len truncation, native launch
and original model inputs/merged outputs remain. No model execution ordering or
attention mathematical rewrite. The count holder is restored in finally.

`VLLM_DBO_COMM_SMS=0` remains explicit and mandatory in parent worker. Before any
vLLM config import, child entry installs only the exact SHA/anchor AgRs config
extension scoped to `raggeddbo.worker.RaggedDBOWorker`, TP1/DP4/EP/twoDBO/CUDA.
Multiprocessing spawn reimports the same entry. Source locks include actual native
DP,ubatch,model-runner,graph files and every parent/receipt ancestor.

Build/check/launch (replace `/W` with actual work path below):

```bash
python3 -B /W/ep-native-ragged-v1/build_config.py \
 --run-id agentx-2000-epdet-native-ragged-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --output /W/configs/agentx-2000-epdet-native-ragged-UNIQUE.json
python3 -B /W/ep-native-ragged-v1/config_check.py --cpu-config-check \
 --config /W/configs/agentx-2000-epdet-native-ragged-UNIQUE.json \
 --output /W/configs/agentx-2000-epdet-native-ragged-UNIQUE.cpu-check.json
python3 -B /W/ep-native-ragged-v1/launch.py --run \
 --config /W/configs/agentx-2000-epdet-native-ragged-UNIQUE.json
# After READY, before any request:
python3 -B /W/ep-native-ragged-v1/run_gate.py --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-native-ragged-UNIQUE \
 --fixture /W/configs/k6-quality-prompts-20261130T1014.json
```

`W=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130`.
Launcher delegates original exact-owned/emptyphysical0123/source/PID/newsession
controls. It stops nothing; root exclusively schedules GPU0–3 and never4–7.

Controller retains original8teacherforced TARGET +8output128 mixed requests,
actual128/4097/65536/prose257 input lengths,cache0/fulltokenIDs, .03/.999 and
all4sticky selector/MoE/FC1/target status. Fixes the original parent
`pool.submit(dict)` API typo at its single callsite. It additionally requires
real-request prepared-ragged growth, frontend cap growth on every rank, and
moved/expert positive deltas for both lanes on every rank. Parent output/target
artifacts and failure records are retained, not overwritten/relabelled.
Cross-stable reference, output24/prefix12/1024longgeneration/history/zeroquery
and actual profiling remain root's next gates before any formal run.

11 CPU tests execute the actual pinned DP sync/dispatch and native slicing AST,
including allrank mixed/zero/single/192puredecode and missingallow fallback,
exact token coverage/real perlane metadata, draft reusesync without newcollective,
aligned prepare once/finally restoration, K5 policy delta and worker/entry/source
origin checks. numpy-backed CPU tensor leaves only; no torch/vLLM/CUDA imports.
Default config-check/launcher/controller are inert. The tests do not establish
CUDA allocator/collective overlap or model numerical correctness; GPU gates do.

# Tiled prefill membership repair

Fresh child of exact `ep-native-ragged-tiled-v1` (manifest32de8a8f...), retaining
nativeDBOv5, ragged real counts, deterministic EP/FC1/MoE streams, stable native
selector semantics and existing full81920 tiled decode. Stage exactly
`W/ep-prefill-tiled-v3`. Source-only preparation; no model/performance pass claimed.

The original native prefill is still called exactly once. One reversible repair
call substitution uses the already GPU-passed tiledV2 kernel, SHA058f12f4...,
with actual FP32 logits, dynamic device starts/ends and width1..65536. No score,
selection membership, tie policy, model, weight, cache or benchmark changes.

Eight private scoring-stream slots allocate guarded cutoff[MAX_ROWS],
meta[MAX_ROWS,4], **flat counts[MAX_ROWS*64*3]**, temp[MAX_ROWS,512] and
status[MAX_ROWS,4] before model/profile/capture. Each call takes a flat prefix
of rows*ceil(width/1024)*3 and views exactly[rows,actual_tiles,3]. It never slices
maxwidth count columns or creates noncontiguous row strides. No hot tensor
allocation or GPU-to-CPU read. Own and original parent-prefill sticky counters
aggregate the same status (no second repair), preserving parent guards/errors/
call counters and extended-gate compatibility. Starts/ends remain device data.

Install order is explicit: existing tiled-decode installer first; verify its
actual installed bytecode against exact SHA-pinned parent plus decode-only AST;
then replace only prefill repair. Native parent initializes once; ragged installs
after aligned inputs. Decode callback stays active. All three once-only validation
boundaries preserve startup status. Default launcher/checker/gates are inert.
No ancestor, runtime/shared source, service, process or GPU was changed here.

Before service build, root must execute the NEW standalone composition gate on
an empty physicalGPU0, serialized after current work. Gate requires exact current
package manifest opt-in, exact existing primitive29 receipt and native source
closure. It does not install service hooks or stop/reset processes. Shell W:

```bash
W=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130
# SHA is the exact manifest digest reported in the delivery note.
CUDA_VISIBLE_DEVICES=0 TASK4_PREFILL_TILED_SHA256=MANIFEST_SHA \
 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -B \
 "$W/ep-prefill-tiled-v3/gate.py" --run-gpu \
 --results /home/zoujiarui/aiinfra/task4/results/prefill-tiled-composition-UNIQUE
```

35 fresh composition controls: widths513/1025/4097/32769/65535/65536 × random/
ties/zero/−inf/+inf, nonzero starts and row lengths0/1/511/512/513/full, poison
workspace and originalnativeonce→exactcallback AST, reference fullrowrepair/
stableoracle/status/guards×3; four stale-positive short-padding controls; two
private graph widths4097/65535 with changedQscores/starts/ends A-B-A and disjoint
allbuffer pointers. All input/output tensors and failure summary retained.
Additional1024row isolated parent/tiled alternating five-sample timings at
4097/32769/65536 are evidence only, never a formal throughput score.

Only a complete exact35case passed receipt can build the service candidate.
`--composition-gate` is that actual summary path; fake/missing receipt is rejected.
The existing primitive29case receipt remains required independently.

```bash
python3 -B "$W/ep-prefill-tiled-v3/build_config.py" \
 --run-id agentx-2000-epdet-prefill-tiled-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --tiled-gate /home/zoujiarui/aiinfra/task4/results/stable-selector-tiled-v2-20261130T1440/summary.json \
 --composition-gate /home/zoujiarui/aiinfra/task4/results/prefill-tiled-composition-UNIQUE/summary.json \
 --output "$W/configs/agentx-2000-epdet-prefill-tiled-UNIQUE.json"
python3 -B "$W/ep-prefill-tiled-v3/config_check.py" --cpu-config-check \
 --config "$W/configs/agentx-2000-epdet-prefill-tiled-UNIQUE.json" \
 --output "$W/configs/agentx-2000-epdet-prefill-tiled-UNIQUE.cpu-check.json"
python3 -B "$W/ep-prefill-tiled-v3/launch.py" --run \
 --config "$W/configs/agentx-2000-epdet-prefill-tiled-UNIQUE.json"
# After READY, before any request:
python3 -B "$W/ep-prefill-tiled-v3/run_gate.py" --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-prefill-tiled-UNIQUE \
 --fixture "$W/configs/k6-quality-prompts-20261130T1014.json"
```

Launcher retains exact nativeparentempty0123/source/ownaccount/newsession/PID
checks; no added stop/reset/signal. All actual gate receipts source-locked.
Combined controller retains originaltarget8 fullvocab .03/.999 +output128×8/
cache0/fulltokenIDs/all4statuses/ragged+bothlaneMoE+frontendcap+all4decodeactivation.
It adds all4prefill stickyerror0/guards/identity and actualprefill callgrowth
(total positive; some short/zeroquery ranks may not run learned prefillselection).
Full targetcrossreference, output24/prefix12/output1024/history/uneven tails,
actual profiling and unchanged formal runner remain root's separate requirements.

13 CPU tests pass: actual parent prefillAST calls nativeonce→exact callbackargs,
reversible oneanchor preservingdecode, actualdecode-installer semantic identity,
flat counts contiguous atallactualtiles includingzero/odd/fullwidth, nohotalloc,
parentstatus aggregation withoutrepair duplication,35receipt omissions rejected,
workerorder+threeboundaries, kernel/ancestorSHA and AST/noGPUimports. CPUchecks
use NumPy/leaves; they do not substitute for CUDAgate. Private newworkspaces add
about191MB/GPU plus guards to allocation profile; reprofile/memorylock required.


V2 fixes the two independent standalone namespace findings without changing
kernels or callback math: builder scopes the combined parent path during import
and execution; model controller scopes combined/ragged/tiled/native package paths
through the delegated controller call and restores sys.path in finally. Two new
CPU checks execute actual parent builder/controller source imports from a clean
child entry context. V1 remains immutable; new GPU receipt must bind V2 runtime
source SHA and manifest, so no V1 receipt is silently reused.


V3 removes an unnecessary diagnostic assumption about the native Python module
name in the standalone gate: current CUDA platforms can load
`vllm._C_stable_libtorch` while registering `torch.ops._C`. It requires the actual
registered native prefill op and records the real already-loaded vllm._C*
library paths/hashes. No source, selector op, kernel, callback or gate limits
change. V1/V2 stay immutable.

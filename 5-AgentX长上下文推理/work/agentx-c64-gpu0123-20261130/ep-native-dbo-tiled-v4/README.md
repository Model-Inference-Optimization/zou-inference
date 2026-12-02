# Native DBO + tiled V2 decode repair

Fresh child V4 of immutable corrected nativeDBO V5. Candidate source only; parent
model correctness/performance qualification is not asserted. Stage exactly
W/ep-native-dbo-tiled-v4. Dependencies: W/ep-native-dbo-v5 manifest45924be9...,
W/stable-selector-tiled-v2 manifest6cbb1e06..., plus every nativeDBO ancestor.
Original nativeDBO/MoE/FC1/selector sources remain untouched.

Decode only. A single exact reversible source substitution in the parent's
selector installer replaces its **repair call** with this child's callback.
Original native SparseIndexerTopk.forward executes once unchanged, with actual
row_ends and original host metadata. Prefill wrapper/repair remain exactly the
parent implementation. Installer is compiled into the parent module's same
globals so `_STATE`, status RPC and begin-validation semantics remain intact.
No double native/repair call or wrapper of the already repaired decode is used.

Full reserved width81920 uses exact tiled V2 SHA058f12f4...; other score widths
use the original parent repair with unchanged full input view. No hot allocation,
no maxwidth-column slicing, no capture-time row-end width specialization. Eight
stream-private slots each preallocate guarded cutoff/meta/counts[8576,80,3]/
temp[8576,512]/status[8576,4] tensors before model/profile/graphs. Prefix-row views
remain contiguous at full tile stride. Device graph replay reads dynamic ends.
Tiled status aggregation is sticky. Status/guard reads happen only at RPC.

Actual V2 GPU receipt is mandatory and hashed. Validator requires29checks:
20width/mode exact parent+oracle+poison+guards×3,4error controls,4stalepositive
shortpadding checks including nonzero starts,NaN+duplicate priority check,
private graphs with changed input/ends, kernelSHA and192×81920timing evidence.
This covers the two source-audit fixes in V2. The earlier root-reported persistent
pipeline graph timing remains historical evidence, not rebranded as a V2 model
pass. Parent original fullwidth81920 decode receipt also remains mandatory.

Worker inherits corrected NativeDBOWorker, installs the child before parent
selector binding, presents/restores exact parent worker identity. ParentV2 emits
original4rank indexer activation marker, so child does not duplicate it. Parent
MoE/FC1/async/aligned/zeroquery/math/status install sequence unchanged. All4rank
`task4_native_dbo_status` files add tiled_decode status. Once-only parent and
child validation boundaries retain startup evidence and clear diagnostic counters
only after READY/beforeANYrequest. All parent numeric/error gates remain.

Build/launch, using existing actual receipts:

```bash
python3 -B /W/ep-native-dbo-tiled-v4/build_config.py \
 --run-id agentx-2000-epdet-native-dbo-tiled-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --tiled-gate /home/zoujiarui/aiinfra/task4/results/stable-selector-tiled-v2-20261130T1440/summary.json \
 --output /W/configs/agentx-2000-epdet-native-dbo-tiled-UNIQUE.json
python3 -B /W/ep-native-dbo-tiled-v4/launch.py --run \
 --config /W/configs/agentx-2000-epdet-native-dbo-tiled-UNIQUE.json
```

Launcher reuses immutable parent launcher with exact child builder/source locks;
retains emptyphysical0123,ownaccount,newsessionPID/start/logsource identity and
no stop/reset/signal actions. Root supervises services/GPU0–3;4–7 never touched.

After READY beforeANYrequest, explicit default-inert gate delegates source-locked
parent16request controller with only targetworker literal/config builder bound
to exact child. Original target8 full129280vocab .03/.999 + output128×8 repeated
alltokenID/zero-cache checks remain. Adds all4tiled stickyerror0/guards/failures
checks after each stage and actual tiled calls growth. Raw parent failures and
requests preserved. It does not claim1024output/prefix/formal qualification.

```bash
python3 -B /W/ep-native-dbo-tiled-v4/run_gate.py --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-native-dbo-tiled-UNIQUE \
 --fixture /W/configs/k6-quality-prompts-20261130T1014.json
```

CPU validation:12tests, including actual parent decode AST execution with exactly
one native call followed by tiled, exact reversible source anchors,29receipt
mandatory rejection controls, no hot allocation/CPU reads, fullwidth contiguous
prefix-row workspace, correctedV5 ancestry/all4status and syntax. No GPU imports.
Default launcher/gate printed execute/runfalse. No server/network/process/GPU
operation performed here; new model composition remains explicitcandidate.


Startup V2 child composes actual root-nativeDBO V5 early config compatibility.
Entry verifies full source package before any vLLM import, then installs the
same source-pinned exact-anchor AgRs allowlist extension scoped specifically to
this tiled child worker plus TP1/DP4/EP/twoDBO/noEPLB/CUDA. argv invokes this entry
so multiprocessing spawn reimports the same extension. It does not broaden the
parent worker list or edit installed config. Original parent worker checks its
compat marker as before. Previous child package stays immutable for history.


ChildV3 retargets root nativeDBOV5 metadata-SM correction: nativeEPV2 precedes
FC1 package in PYTHONPATH, and parent worker verifies actual epdiag.integration
origin before install. No previous package changes. `config_check.py
--cpu-config-check --config /W/configs/ACTUAL.json --output
/W/configs/ACTUAL.cpu-check.json` validates source-only module-resolution without
importing CUDA/vLLM: tiledworker/nativeDBOworker/nativeEPintegration/FC1/MoE exact
origins, actual full config builder equality, original prefill/decode validators,
extendedFC1receipt and actualfourrankadmission receipt, tiled29receipt and pinned
config-compat AST parse. It records `actual_VllmConfig_instantiated=false`;
server runtime import/device-dependent config remains root's action. This check
must run using actual server files; local test only validates its source logic.


Child V4 retargets actual nativeDBO V5 (manifest45924be9...) after the observed
paged-MQA schedule metadata warmup failure. Parent V5 explicitly sets and its
worker requires `VLLM_DBO_COMM_SMS=0`. This child additionally rejects an omitted
or nonzero reservation in both builder and CPU config check. Regression test
exercises omitted/20/1 rejection and zero acceptance with a stub parent builder,
and pins actual V5 worker guard/source manifest. No old source package changed.
The decode primitive/callback/workspace, original metrics and numerical gates
are unchanged. All 12 CPU tests pass; no GPU/remote/network action performed.

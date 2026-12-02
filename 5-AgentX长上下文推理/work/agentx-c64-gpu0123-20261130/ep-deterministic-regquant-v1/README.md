# Native EP deterministic model diagnostic

CPU-prepared, execution-ready diagnostic path; GPU compilation and model validation are pending. No live/staged project file was changed. This package is a new configuration with explicit differences, not a performance claim for the optimized baseline.

## Implementation

- Clean TP1/DP4/EP4 native vLLM prepare/finalize, BF16 all-gather/reduce-scatter, no DBO, no inherited Task3/sitecustomize/packet/fused-map/ownership/FP8 dispatch. Original model/checkpoint/FP8 KV/indexer/max context remain. maxseq32/budget8576/K5 remain; native CPU offload96GiB replaces private SharedFS. Memory utilization0.86 leaves route scratch headroom. Original custom sparse nativePV loader is also absent in this clean diagnostic. These differences prevent attributing a pass solely to atomic scatter; they identify whether a native deterministic EP baseline can satisfy the unchanged threshold.
- Reuse exact EPv2 adapter source with original validations, expert-map ownership and invalid/nonlocal route remapping. Only the atomic-plan rejection and final execution call in `apply` are source-anchored replacements. Original `__class__/super` closure retained. Workspace shaping retains original parent native scratch plus two aligned route remap arrays.
- Explicit `Caps(deterministic_output=True)` and grouped dynamic M128 for every positive M, including1/7/16/31 tails. No micro/direct route, no dropping of legitimate shapes. Tiny-decode is explicitly disabled before process creation. All positive route-domain plans allocate M*6*4096 BF16, not the atomic placeholder row. The zero-token path returns normally.
- Isolated `FunctionType` clone of the actual native `b12x_moe_fp4` function uses original bytecode/globals except one local `_launch_dynamic` wrapper. That wrapper requires deterministic grouped topk6/H4096, verifies full BF16 route capacity, calls `route_output.zero_()` on **every invocation**, then calls the original native dynamic launch. Native fixed-order topk sum remains unchanged. No installed/native function or global execution alias is mutated. Graph capture records the per-invocation clear; EP missing/nonlocal routes remain zero instead of retaining poison across A/B/A replay.
- Native FC1 implementation is used (no register candidate), with native deterministic pair-index interpretation. FC2 and fixed topk reducer are exact installed native implementations. New diagnostic provider plans have distinct key `epdiag-native-grouped128-det-v1`, explicit deterministic native compile keys and isolated new process/config; no already captured graph switching.
- Fresh worker has native diagnostic base only; base installs original copied indexer cap/reserve and isolated deterministic EP subclass before model loading. The probe subclass calls `super()` once then installs unchanged bounded target probe source SHA15248d...e932. No old parent class guard is weakened. `epdiag_status` inspects actual loaded target and draft providers and all plan reduction/route shapes; it fails if any unexpected provider/plan appears.
- Original target probe is default disarmed with original runner methods untouched. Bounded teacher-forced request capture, exact tokens/prefix/query position/request/rank keys, full vocabulary, once-only logits result, strict multiplicity and original3%/.999 thresholds remain. This diagnoses selected target rows, not full-model correctness or performance.

## Source and CPU checks

`native-pins.json` locks exact adapter-adjacent native B12X/vLLM, FC1/FC2/dynamic/intrinsics/tuning/API/reducer bytes. Package SHA opt-in verifies every package file before installing. Launcher also source-locks package/native/indexer/entrypoint bytes. It rejects source extras, symlinks and pycache; stage source-only with `PYTHONDONTWRITEBYTECODE=1`.

11 CPU tests passed: actual EPv2 class body+original super closure, only two declared apply changes, unchanged non-EP fallback; actual fullMtopk plan method across1/7/16/31/32/128/224/4097/8576/34304 and capture guard; every-invocation clear-before-native with poison and native alias preservation; original workspace formula plus remap, zero-token return; clean config and worker parent-super-probe order; thresholds/source pins/inert defaults. No Torch/vLLM/Triton/CUDA imported during these tests. CUDA compile/run and hardware validation remain pending.

## Root-only later execution

Wait for the ongoing TP4 control and standalone EP causal gate. Stage this whole package source-only at `$W/ep-native-deterministic-v1`, leaving all previous packages unchanged. This package has no stop/kill/reset/cache delete or formal submission. Root exclusively schedules GPU0–3; never GPU4–7.

Build a fresh config after staging so package SHA is computed from the staged manifest:

```sh
PYTHONDONTWRITEBYTECODE=1 python build_config.py --run-id agentx-2000-epdet-reference-UNIQUE \
  --output "$W/configs/agentx-2000-epdet-reference-UNIQUE.json"
python launch.py --config "$W/configs/agentx-2000-epdet-reference-UNIQUE.json"
python launch.py --config "$W/configs/agentx-2000-epdet-reference-UNIQUE.json" --run
```

`launch.py` defaults inert. Explicit --run checks exact clean config/package/native hashes/account, empty physical GPU0–3 and free port18121, creates fresh result/source locks and launches with the exact explicit environment. It never merges inherited environment or stops anything. A failure remains evidence. Startup/OOM/compile error must be reported rather than reducing fidelity or silently changing tiles.

After root observes service readiness and all four `[epdiag-deterministic]` markers, run the same fixed-ID fixture produced by the prior output gate. The runner checks exact source lock, GPU mapping, drained queues, actual target/draft deterministic provider plans, and records them before each stage. Single then mixed requests are unchanged128/4097/65536 code and257 prose, maxoutput1/cache0/explicit ranks:

```sh
D=/home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-reference-UNIQUE
python run_gate.py --run --service-dir "$D" --fixture "$FIXTURE" \
  --output "$D/target-probe-self1" --stage self1 --cohort both
python run_gate.py --run --service-dir "$D" --fixture "$FIXTURE" \
  --output "$D/target-probe-self2" --stage self2 --cohort both
python compare.py "$D/target-probe-self1-single" "$D/target-probe-self2-single" --output "$D/self-single.json"
python compare.py "$D/target-probe-self1-mixed" "$D/target-probe-self2-mixed" --output "$D/self-mixed.json"
```

Repeat third control if needed, retaining all binaries/statuses/requests/receipts. Passing selfrepeat establishes only this different diagnostic stack's selected rows; prior custom EP failures remain failures and need separate isolation. No quality/full-model/formal eligible receipt is produced.

## V2 attention workspace correction

The v1 startup failed during FULL_DECODE_ONLY graph capture at22/32 before any quality requests: native `flashinfer_sparse.py` allocates128MiB per device, and FlashInfer's resolved functional plan requires a larger caller workspace. Eager execution can silently allocate separate fallback temporaries, but CUDA capture correctly rejects insufficient caller storage. This is a native attention capacity issue; no EP quality result was measured.

V2 adds only `epdiag/attention_workspace.py` to the integrated diagnostic: verify exact native sparse-attention source, exact context327680/maxseq32/budget8576, empty per-device workspace cache, before model/graph; change native capacity128MiB→512MiB. Retain the original native getter, dtype/device allocation, attention plan/policy/QK/PV/LSE/math and graph behavior. The exact same capacity adjustment already exists independently in the previous320K runtime's `balanced_k4_20261115/context_workspace.py`; V2 does not install the legacy runtime. Additional reservation384MiB per physical GPU is present during native profiling and accounted before final cache sizing/capture. No allocation growth or fallback occurs during replay.

V2 sourcepins include native `flashinfer_sparse.py`, FlashInfer `_prepared.py`, `_execution.py`, `_policy.py` and `_core.py`. The new CPU tests call the real native `_workspace_tensor_view` function with mocked storage capacity (a representative192×64×16×512 scratch partition fails128MiB and fits512MiB). This checks exact byte/alignment logic but does not claim that the mocked split count is the observed runtime plan or prove all runtime plans; graph capture is still mandatory root verification. Thirteen CPU tests pass. V1 remains unchanged and failed; no GPU result is created by V2.

Stage V2 source-only at `$W/ep-native-deterministic-v2`; use its builder/launcher and fresh `agentx-2000-epdet-*` generation. All earlier root-only commands apply. Preserve v1 errors and wait for the current TP4v3 task before scheduling physical0–3.

## Single performance overlay: deterministic-compatible FC1 register requantization

This hybrid retains the workspace-corrected V2 nativeEPdet stack and adds exactly one compute overlay. It does not add FP8dispatch, packet, ownership, DBO, graphvarlen or another transport. Existing FC1 registerepilogue source already carries deterministic pair-index//topk interpretation; its registereligibility alone excludeddeterministic mode. The new isolated copy changes only that one eligibility conjunction, retaining BF16activationrounding, scale/UE8M0/MXFP8 outputs, matrix loops, tile scheduling, barriers and pair-index conversion. It avoids sharedactivation staging+reload for FC1. Actualgain unknown; requires fullbytegate first.

`fc1det/integration.py` installs only the two exact nativeFC1factory references and nativecompiler+_implcompileralias after parentEPdet installation beforemodel load. New source-digest compilerkey `epdiag.fc1.register.deterministic` separates specialization. Nativeparent, workspaces, everyinvocation routeclear, FC2fixedsum, attentionworkspace512MiB and targetprobe are unchanged. Thecandidateonly supportsparentplainM128 path. Actualprovider status includes newFC1state; nofullmodelqualification.

`fc1_gate.py` is defaultinert. Explicit--run reuses source-pinned originalFC1byte/timinggate, adapting physicalGPU0–3 (default0), bothreference/candidate deterministic=True, and tokenmap pairindex with topkslot preserved underchangedinputgraph. It tests sourceM128/E64 full/partial/zerorows/zeroinput/mixedscale and changedgraphA/B, guards and entireintermediatebytes, thentimings. Reference iscurrentnativeFC1. NoGPU4–7, processsignals, modelload orformal. DefaultsourceM128 isactualhybridregime; source16/64availableoperatoronly. Candidateconstructor/factory/keymustmatchsource; gate failure remainsfailed.

Hybrid model install requires `TASK4_EP_DIAG_FC1_GATE` pointing to exactownTask4results `summary.json`: successfulsource128/E64 sevenbyteexact/guardcases, exactcandidateSHA andtimingentry. Launcherrejectsmissinggate. This ensuresnoCPUtestisinterpretedasCUDAqualification.

Stage source-only at `$W/ep-deterministic-regquant-v1`. Root laterafterbaseline selfstable andGPU0empty:

```sh
CUDA_VISIBLE_DEVICES=0 TASK4_EP_DIAG_PACKAGE_SHA256=<this manifest SHA> \
  python fc1_gate.py --run --gpu 0 --output /home/zoujiarui/aiinfra/task4/results/epdet-fc1-gate-UNIQUE
python build_config.py --run-id agentx-2000-epdet-regquant-UNIQUE \
  --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-gate-UNIQUE/summary.json \
  --output "$W/configs/agentx-2000-epdet-regquant-UNIQUE.json"
```

Thenexistingexplicitlauncher/targetselfrepeat compare+output/cachequalifier. Parentbaselineandhybridmustbothpasssameoriginal3%/.999 andstrictfulloutputs; standalonespeedupdoesn'tequalmodelgain. FifteenCPUtests pass (13V2+sourceoneanchoractualconstructor/pairmap and sourceboundGPUgatephysicalscope). NoGPUcompile/run, HTTP/remotewrites or installedpackageedits occurred. BaselineV1/V2packages remainimmutable.

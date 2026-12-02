# Prefill without ragged splitting

Fresh ablation, stage `W/ep-prefill-no-ragged-v1`, where
`W=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130`.
No GPU/remote/request/process/installed or ancestor changes by preparation.
Root owns deployment and physicalGPU0–3 only.

Exact parent prefillV3 manifest
`e33e41e46adfc17588438f5532287110df69f6cb7b8d133d668dba580221e2ec`;
original worker SHA256
`88857be0d77453ba41ded639777af8b80df151e88c173ca39eef97b70fac7b13`.
All transitive nativeV5/ragged-source/tiled/MoE/FC1/selector/native source and
operator receipts remain pinned. Keeping ragged source in ancestry does not
mean it is installed.

Initializer is exact prefillV3 initializer with only
`self._ragged=ragged.install(self)` removed. Source class/import/contract names
bind the fresh worker; status explicitly reports raggedactive=false. It directly
inherits NativeDBOWorker, so it never installs ragged and then tries to undo it.
Native parent once, tileddecode→prefill installation,3validation boundaries,
nativeBF16 communication, aligned staging, native zero-query, qualified MoE
stream/cap, FC1, K5/8576/32 and original engine settings stay unchanged.
PV/packet remain OFF. Native zero-query may still add its own dummy work; this
candidate does not rule that path out or claim it explains observed drift.

Fresh worker `raggedoff.worker.PrefillNoRaggedWorker`. Self-contained early
compatibility at `raggedoff/config_compat.py` scopes that identity, retains native
DBO marker and requires ragged opt-in absent, zeroSM and physical0123. Builder
removes only ragged envoptin/hash in addition to fresh worker/entry/sourceidentity.
All actual receipts and mathematical configuration remain inherited.

```bash
python3 -B "$W/ep-prefill-no-ragged-v1/build_config.py" \
 --run-id agentx-2000-epdet-prefill-no-ragged-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --tiled-gate /home/zoujiarui/aiinfra/task4/results/stable-selector-tiled-v2-20261130T1440/summary.json \
 --composition-gate /home/zoujiarui/aiinfra/task4/results/prefill-tiled-composition-20261130T162521Z/summary.json \
 --output "$W/configs/agentx-2000-epdet-prefill-no-ragged-UNIQUE.base.json"
python3 -B "$W/ep-prefill-no-ragged-v1/config_check.py" --cpu-config-check \
 --config "$W/configs/agentx-2000-epdet-prefill-no-ragged-UNIQUE.base.json" \
 --output "$W/configs/agentx-2000-epdet-prefill-no-ragged-UNIQUE.cpu-check.json"
python3 -B "$W/ep-prefill-no-ragged-v1/describe.py" \
 --config "$W/configs/agentx-2000-epdet-prefill-no-ragged-UNIQUE.base.json" \
 --output "$W/configs/agentx-2000-epdet-prefill-no-ragged-UNIQUE.basepins.json"
```

`describe.py` emits existingcachewrapper schema with actualworker/manifestenv/
entry/compatSHA/fullsourcepins. Root can apply the immutable cachewrapper to
basecfg/descriptor, retain source closure and existing ownmount controls. No
new controller framework here; root binds original strict .03/.999 fixtures and
native/tiled status with raggeddisabled evidence, no raggedactivation requirement.

For direct unwrapped deployment, `launch.py --run --config ACTUAL.base.json`
delegates exact immutable native owned launchers plus childsourcepins. Empty
physical0123/ownaccount/source/PIDstart checks retained, stopsnothing. For
wrapped config root uses existingcachewrapper launcher and exact descriptor.
Defaults launcher/check inert. No model correctness or throughput claim.

8focused CPU tests pass: fullparent/sourcehash; actual initializer AST differs
only by removedinstall; actual execution shows decode→prefill→nativeonce with
no raggedinstall/statuscalls and failureidentity restoration; original3once
boundaries; clean actualparent import; exactargvdelta/env; earlycompat/source
namespace and syntax/noCUDAimports. Old failures remain failed. Actual model
self/crossstable/output/cache/history gates remain root's next steps.

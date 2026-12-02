# Native ragged DBO + tiled decode

Fresh combined candidate on immutable nativeDBOv5. Stage exactly
`/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-native-ragged-tiled-v1`.
Only physical GPU0–3; scheduling/deployment remains root-owned. No source edits
to ancestors or installed packages, no GPU4–7 access, no stop/reset/signal action.

Immutable dependencies:

| Package | Manifest SHA256 |
| --- | --- |
| ep-native-dbo-v5 | 45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec |
| ep-native-ragged-v1 | 4d94b6d26242c5aa1418af58fa9f1106781cb7ce0e668cb6919c9ec6eacb1e51 |
| ep-native-dbo-tiled-v4 | 3d9593b192bda6a30572f168dcf08e7556fdf73561c794625d7f33beab988b1b |

Every transitive nativeDBO/tiled primitive source and actual receipt remains
locked. This package imports both runtime implementations directly rather than
copying them. Separate model-level ragged/tiled changes were not runtime
qualified when this candidate was prepared; this composition asserts no parent
model pass and no performance improvement. Root may qualify them separately
before considering the combined candidate.

The single worker installs tiled callback before parent selector binding, calls
`NativeDBOWorker.init_worker_extension` exactly once, restores combined identity
in `finally`, then installs ragged after the parent aligned/MoE runtime. It does
not call either child worker initializer. Original native selector runs once;
prefill math is unchanged. Parent target probe/FC1/MoE/AgRs/zero-query methods
remain inherited. One validation RPC invokes parent selector boundary once and
tiled boundary once. One status RPC adds both child statuses to the original
parent state and writes exactly one rank file.

Ragged keeps actual per-rank floor/remainder lane sizes, native attention FIFO,
native aligned lane positions/slot mapping and no interrank padding. The K5
pure-decode≤192row fallback retains native graph dispatch. Tiled decode uses its
existing8guarded stream-private preallocated workspaces and actual passed
standalone29-case receipt. `VLLM_DBO_COMM_SMS=0` remains required. The new early
entry's allowlist hook is scoped only to this exact combined worker; it does
not install two competing config hooks or broaden either original hook.

Set `W=/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130` in the shell
for the following explicit commands. Replace `UNIQUE` with a fresh generation.

```bash
python3 -B "$W/ep-native-ragged-tiled-v1/build_config.py" \
 --run-id agentx-2000-epdet-ragged-tiled-UNIQUE \
 --prefill-gate /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-20261130T1316/summary.json \
 --decode-gate /home/zoujiarui/aiinfra/task4/results/stable-decode-20261130T1348/summary.json \
 --fc1-gate /home/zoujiarui/aiinfra/task4/results/epdet-fc1-extended-20261130T1223/summary.json \
 --admission-receipt /home/zoujiarui/aiinfra/task4/results/frontend-admission-v3-20261130T1355/controller-summary.json \
 --tiled-gate /home/zoujiarui/aiinfra/task4/results/stable-selector-tiled-v2-20261130T1440/summary.json \
 --output "$W/configs/agentx-2000-epdet-ragged-tiled-UNIQUE.json"
python3 -B "$W/ep-native-ragged-tiled-v1/config_check.py" --cpu-config-check \
 --config "$W/configs/agentx-2000-epdet-ragged-tiled-UNIQUE.json" \
 --output "$W/configs/agentx-2000-epdet-ragged-tiled-UNIQUE.cpu-check.json"
python3 -B "$W/ep-native-ragged-tiled-v1/launch.py" --run \
 --config "$W/configs/agentx-2000-epdet-ragged-tiled-UNIQUE.json"
```

Launcher delegates exact nativeDBOv5 and its ancestor launcher, adding only
combined builder/source/receipt locks. It retains emptyphysical0123 and
own-account PID/start/newsession/identity restrictions; it stops nothing.
Default invocation prints execute=false and performs no lifecycle action.

After READY, before any real request:

```bash
python3 -B "$W/ep-native-ragged-tiled-v1/run_gate.py" --run \
 --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-2000-epdet-ragged-tiled-UNIQUE \
 --fixture "$W/configs/k6-quality-prompts-20261130T1014.json"
```

The gate executes immutable ragged controller with only reversible combined
worker/source opt-in identity substitutions and explicit builder bindings.
It retains target8 fullvocab .03/.999 + output128×8 repeated fulltokenID/cache0,
raw original failures, every-rank prepared-ragged growth, bothlane MoE moved and
expert growth, and actual frontend cap growth. It also checks all4 tiled
sticky error0/guards/identity after every stage and requires tiled call growth
on **every rank**. Combined failure is saved even if the parent subgate passed;
the combined completion file exists only when all checks pass. Original target,
output and status artifacts remain unchanged.

Bounded pass is not extended cross-stable/prefix/history/output1024 or formal
qualification. Root must compare against stopped stable1400 artifacts, extend
original output24/cache12 and full output/history, then run unchanged official
AgentX C64/1200s runner. No short/canceled result may become a formal score.

CPU validation:12integration tests pass, including actual worker execution with
stub runtime leaves, parent init once and failure identity restoration, actual
native launcher delegate/builder/locks with no process spawn, actual original
ragged controller execution with injected failure and raw failure preservation,
zero-SM rejection, namespace collision, every-rank activation and exact early
identity. Source-only checks import no torch/vLLM/CUDA. CPU tests are not device
correctness or performance evidence.

# PCIe RS on real MoE partials

This independently tests the packet quantization, original packet AllGather,
actual W4A8 MX MoE and original BF16 NCCL ReduceScatter already used in the
project. A narrow subclass adds PCIe BF16 ReduceScatter **of the same snapshot
of the actual local MoE partials**. It does not recompute a separate MoE arm.
Therefore cross-path output differences isolate reduction ordering, while
repeated runs also expose existing MoE noise.

The original adversarial-cancellation gate remains failed and untouched.
This separate gate asks whether real MoE partials meet the unchanged project
limits (relative L2 <= 0.03, cosine >= 0.999). It retains a CPU FP32 sum oracle
of all four rank partials, then slices the exact destination rank. Both native
and candidate oracle errors are reported. Controlled zero inputs must remain
exactly zero. Packet fields, padding and route ownership use the original gate.

Eight local row sizes 32,48,64,80,96,112,128,160, int32/int64 routes,
random/rotating/rank0-only/one-active/zero inputs, two changed-input groups,
three self repeats, eager and changed-input graph execution, independent lane
IPC workspaces, and graph/eager/graph lifecycle tests are required. Two four-rank
IPC variants use the fixed valid 8-block/256-thread launch. No timing or model
throughput claim is produced.

CPU preparation: `python3 -B verify_cpu.py`. It blocks torch/vLLM/FlashInfer
imports, checks scopes/negative launch cases, source pins, and executes the
actual candidate class AST against inert input/workspace fixtures to prove it
reduces the parent partials and separates lane/eager/graph buffers.

Only the experiment owner may launch four GPUs after prior work has stopped.
Use GPUs 0,1,2,3 only, pinned task3 Python, isolated experiment runtime loader,
per-run caches and a short TMPDIR, as with `scripts/packet_grid_gpu_gate.py`.
The gate requires `--run-gpu --output-dir` with a new directory under the
isolated experiment's `results/`. It never stops services or manages ownership.

This is a same-stream two-lane operator/lifecycle gate. It does not qualify
native DBO threads, overlapping production graph transport, complete model
correctness or any official benchmark score. Root must review results before
any production adapter is developed.

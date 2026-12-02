# Task4 attention scale reduction candidate

Inactive CPU-prepared SM120 candidate. It targets only DSV4, 64 query heads,
BF16 QK, dual cache, two head groups, and covers both masked and fulltile paths.
Model hidden width 4096 is distinct from attention head dimension512.

For each head scale, four adjacent lanes formerly issued four shared signed
`atomicMax` operations. Full-warp XOR shuffles at offsets 1 and 2 first reduce those exact signed bit
patterns within disjoint four-lane groups; lane 0 issues one shared atomic.
There are 7,168 → 1,792 shared atomics per 64-entry tile, eight contenders per
scale instead of 32, no new shared memory, and no new CTA barriers. Shuffle
overhead and register changes can reverse any performance benefit.

The candidate has its own copied/pinned headers and dispatcher, a unique JIT
name, and an explicit factory. There is no install function and no launch
configuration/service hook. Source setup and checks use Python stdlib only.
The original task3 venv and task4 runtime dependencies stay unchanged.

CPU commands (within this directory):

```
PYTHONDONTWRITEBYTECODE=1 python3 prepare.py
PYTHONDONTWRITEBYTECODE=1 python3 verify_cpu.py
PYTHONDONTWRITEBYTECODE=1 python3 verify_gate_cpu.py
PYTHONDONTWRITEBYTECODE=1 python3 compile_cpu.py
```

`compile_cpu.py` sets `CUDA_VISIBLE_DEVICES` empty and only invokes offline
nvcc/cuobjdump. It builds direct kernel instantiations for the two H64 targets
and one H32 control. It never loads a CUDA module or launches a GPU operation.

The future owner-controlled GPU gate is `gate_gpu.py`. Default execution
prints the plan and imports no torch. Its `--execute` mode requires exactly
one allowed, unused physical GPU 4/5/6/7 and an explicit fresh result path under
task4/results. It uses separate reference/candidate module handles, same raw
inputs, byte-exact output/LSE checks, empty/masked/tail rows, two disjoint
histories, cache ownership mutations, graph replay with changed inputs, and
alternating AB/BA CUDA-event timings. This gate has NOT been run for this
candidate. Do not infer numerical parity or speedup from CPU compilation.

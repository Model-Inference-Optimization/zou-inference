# PCIe BF16 reduce-scatter gate

This is a standalone operator gate, not a model throughput score. It must be
launched by the experiment owner only after the current four-GPU job is stopped
and GPUs 0–3 are verified free. It does not stop services or claim ownership.

Use the pinned task3 Python, an **empty PYTHONPATH**, no TASK3/TASK4 runtime
bootstrap, and `PYTHONDONTWRITEBYTECODE=1`. Inheriting the model service's
sitecustomize/PYTHONPATH is unsupported: its loader rewrites copied source paths
and installs model-specific adapters that do not belong in this isolated gate.

Set `CUDA_VISIBLE_DEVICES=0,1,2,3`, `NCCL_PROTO=Simple`,
`NCCL_MIN_NCHANNELS=8`, `NCCL_MAX_NCHANNELS=8`, `OMP_NUM_THREADS=2` before launch.
The script fixes all its compiler/tuning caches inside the new result directory.
Use a unique, nonexistent `--output-dir` under the isolated experiment's
`results/`. A launch must use four workers, e.g. pinned Python with
`-m torch.distributed.run --standalone --nproc_per_node=4 gate.py --output-dir ...`.

CPU-only validation is `python3 -B verify_cpu.py`; it neither imports the GPU
stack nor runs kernels. `source-manifest.json` pins the installed API/CUDA closure.
`cpu-evidence.json` is only a preparation gate, not GPU qualification.

GPU scope: eight local output row sizes (32 through 160), H4096, BF16,
zero/random/cancellation/signed-extreme/skew inputs, three reference/candidate
repeats, every admitted four-rank fixed tactic, optional native offline tuner,
two independent workspace/stream lanes, changed-input CUDA graph replays and
interleaved eager calls. Reference uses the actual PyNccl reduce-scatter API;
workspace tuning uses a separate torch NCCL group. Gloo handles control only.

Each timing reports the maximum of four rank-local CUDA-event times, with
forward and reverse arm ordering. Both eager and captured batches are timed;
captured timing avoids treating Python dispatch cost as device latency.
Numerical checks retain relative L2 <= 0.03 and cosine >= 0.999, report a stricter
allclose check too, and require exact oracle output for controlled values.
Adversarial cancellation may fail NCCL-vs-FP32 accumulation agreement; this is
preserved as a failed gate, not silently waived.

Successful runs write rank evidence and `summary.json`. Failed ranks preserve
their own evidence and re-raise; torchrun owns termination of peers. Failed
collectives are not forced through a potentially hanging collective destructor.
Root may terminate only the recorded standalone process group if a timeout is
required. No shell script performs broad process termination.

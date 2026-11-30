# FC2 routing-metadata/address reuse candidate

This package is inactive and has not executed on a GPU. It is a standalone materialized W4A8 FC2 candidate, restricted to source M16/M64/M128, native N256-packed E2M1 weights, FP32 routing/down/global scales and scalar or per-expert global scale. Unsupported direct routes, trellis and N64 repacks explicitly raise. No service, shared venv or task3 source was modified.

The original FC2 epilogue reloads token IDs/route weights and rebuilds the output pointer for every N8 fragment. The initial hoist-only candidate reduced these loads but introduced extra divergence. The final candidate caches each valid row's scale and byte address once, then uses a predicated PTX plain store or atomic reduction in the original nt/blk/lo/hi source order. MMA, staging, barriers and scaling expression order are unchanged. Invalid rows perform no metadata load or global store. Their inactive scalar conversion can execute without a side effect.

Offline compilation uses the same OptLevel(2) as installed W4A8 launch code, block128/min_blocks_per_mp2/stages2, with no JIT engine or driver call. It substitutes only the known SM120 128KiB/SM architecture metadata for CuTe's occupancy calculation. NVIDIA's Blackwell tuning guide section1.4.1.1 states CC12.0 has128KB per SM: https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy. The separate per-block limit is not the value requested by this compiler attribute. Every exported driver operation and torch CUDA initialization/query entry point is trapped; evidence records zero attempted calls.

Final baseline/candidate static SASS counts (scalar and per-expert scales are identical):

| Source M | Plain store instructions | Atomic instructions | LDG | Registers | Dynamic shared memory |
|---|---|---|---|---|---|
|16|561 →505|593 →537|21 →9|90 →90|22528B →22528B|
|64|1154 →946|1274 →1082|69 →21|164 →164|34816B →34816B|
|128|1162 →962|1282 →1090|69 →21|166 →166|34816B →34816B|

All24 compilations have zero stack/local memory, unchanged1024B static shared alignment allocation, unchanged64/16 MMA counts and unchanged staging/barrier counts. These are static compilation observations, not performance gains. The full K-loop may dominate runtime. `cpu-evidence.json` also proves18,432 row/lane/half/valid-length cases with192,768 ordered valid stores and286,464 predicated invalid store positions. AST compares every unaffected method and the mainloop prefix against the frozen reference.

Reproduce CPU work:

```sh
PYTHONDONTWRITEBYTECODE=1 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_metadata/compile_cpu.py
python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_metadata/verify_cpu.py
python3 /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_metadata/gate_gpu.py
```

Root-only GPU commands, after the four-GPU allocation is free (gate itself refuses occupied4–7 and never signals anything):

```sh
CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_metadata/gate_gpu.py --execute --gpu 4 --experts 8 --output /home/zoujiarui/aiinfra/task4/results/fc2-metadata-e8-YYYYMMDDTHHMMSSZ
CUDA_VISIBLE_DEVICES=4 PYTHONDONTWRITEBYTECODE=1 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python /home/zoujiarui/aiinfra/task4/runtime/patches/task4_fc2_metadata/gate_gpu.py --execute --gpu 4 --experts 64 --output /home/zoujiarui/aiinfra/task4/results/fc2-metadata-e64-YYYYMMDDTHHMMSSZ
```

The standalone gate uses8 or64 experts, ragged0/1/2/3 source-tile publication, nonidentity expert bases, all sourceM sizes, scalar/per-expert scales, plain/atomic output, partial/empty/expert-tail rows, finite mixed A/B scales, signed/zero routing weights, constant-output analytical checks, wild inactive token IDs and NaN inactive route weights. It compares whole output bytes, input immutability, output guards and untouched invalid rows. Changed-input CUDA Graph replay mutates payload, scale bytes, token maps, route weights, alpha and valid rows. Alternating A/B timings use identical captured kernels and options. It does not import or launch a model.

Semantic limits: deterministic stores require unique token-major pair destinations as in the original contract. Atomic correctness cases use unique routing, plus an exact power-of-two collision sum32; arbitrary colliding BF16 atomics are arrival-order sensitive even in the baseline and cannot be asserted bitwise across independent launches. The candidate retains the same atomic primitive and source operation order, but static evidence cannot prove identical inter-CTA arrival order or model results. After isolated qualification, any process-local integration must be separately source-pinned and tested in the complete deployed model. No integration hook is included here.

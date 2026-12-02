# Task3 mHC single-pass candidate

Default **off**. No shared source or startup file is changed. GPU validation and
whole-model performance are **NOT RUN** at delivery.

Upstream: [vLLM fork, pinned source](https://github.com/yhfgyyf/vllm-deepseek-v4-sm89/blob/e9bb00a28e433a3b80b81f80ea4de45822d88e20/vllm/model_executor/kernels/mhc/tilelang_kernels.py).
The single-pass decision and complete-key warmup selection are adapted under
Apache-2.0. Copyright contributors to the vLLM project; see `LICENSE`.

Local adaptations: explicit opt-in, deferred import hook, exact installed-source
SHA256 guard, and scope restricted to hidden 4096 / hc_mult 4 / tokens 1–4 on
CUDA SM100+. Other shapes use the original selector. The kernel body, dispatch,
and launcher remain unchanged. Normal module import completes before patching.

## Activation in a new worker

Make this directory importable and call:

```python
import mhc_single_pass
mhc_single_pass.install()  # active only when TASK3_MHC_SINGLE_PASS=1
```

An explicit `install(enabled=True)` also opts in. Call before mHC is imported,
before model warmup or CUDA Graph capture. Late installation is rejected.
`pending_import` means the hook is registered, not GPU validation.

## Validation

CPU contract script accepts `--source` pointing at the installed
`vllm/model_executor/kernels/mhc/tilelang_kernels.py`. It uses real source AST
and shape-only stand-ins; no torch/vLLM import or GPU work.

`cuda_canary.py` without options returns `NOT_RUN`. During a coordinated idle
window, run it with the task3 Python environment and `--execute --gpu 4` (or
5–7). It checks that selected GPU is idle, then exposes only its UUID. It tests
original-path numerical parity, all selected warmup keys, CUDA Graph capture,
replay and changed-input replay. It does not load weights or benchmark serving.

## Interpretation

C128/DP4 normally has many more than four actual tokens per microbatch. Count
**executed, padded per-microbatch shapes**, including graph bucket sizes, before
adding this candidate to a serving combination. Python invocation counts during
graph capture are not replay frequencies. Upstream small-kernel speedups are
not task3 C128 throughput gains.

# Operator-only local EP microbenchmark

`benchmark_local_ep.py` is prepared but has not been GPU-run by the author.
Only the parent owns GPU allocation and service scheduling. Run it on exactly
one free GPU from 4/5/6/7, with the established Task3 runtime PYTHONPATH and
the research directory available for imports. It requires explicit `--run-gpu`.

The default gathered shapes are M32/192/768/4096. The target C128/K5 verification
example has gathered M768 and balanced DP source M192 per rank. The benchmark
actually creates one gathered input on one GPU; source counts in its metadata
are illustrative, not a claim that an all-gather ran.

Both arms use one E64 weight owner and the same sparse routes over global E256:

- `native_local_ids`: B12x with precomputed local IDs; a compute lower bound.
- `remap_plus_local`: the adapter's route mapping followed by the same B12x
  execution. Its internal output/scratch resets remain inside the timed call.

Gather, reduce-scatter, optional MXFP8 input transport, attention, model loading,
and Python invocation wall time are outside the boundary. Results cannot be
reported as distributed MoE latency, end-to-end layer speed, or service TPS.

## Tuning and correctness

Both arms scan the same candidate set independently. Dynamic plans sweep
tile M16/32/64/128 and direct/grouped routing; repeated configurations are
deduplicated. Launch-grid caps are only proposed under the installed B12x
contract's 64-routed-row ceiling. Every override passes
`validate_moe_decode_config` before planning; unsupported configurations are
recorded. The default tiny micro path has no extra tuning knobs in this sweep.
`--default-only` is diagnostic and cannot support a tuned comparison claim.

Before timing each arm/configuration: warm compilation, poison scratch/output,
compare against the default local kernel, require exact zero for all-nonlocal
routes, and check CUDA graph replay. The default gate is relative L2 ≤ 3% and
cosine ≥ 0.999, explicitly only a synthetic sanity filter. Same-kernel repeat
variation is recorded. See `NUMERICAL.md` for the stronger independent E256/E64
decomposition and the limits of the synthetic reference.

The generator allocates native-format synthetic E64 weights, never loads or
modifies official model weights. B12x repacks those allocations once in place.
All arms retain the same prepared owner. Allocations, input generation,
planning, compilation, validation, and JSON output occur outside timing.

## Timing and interpretation

The default timer is FlashInfer CUPTI with CUDA graph and cold L2.
`cupti-python >=13` is required for that mode and silent fallback is rejected;
this avoids falsely describing a hot captured closure as a cold-L2 measurement.
The current runtime has no `cupti-python` distribution. Operators can explicitly
select `--timer cuda-event-flush`: each graph replay follows an untimed scrub
of max(256 MiB, 2 × device L2), with preallocated scratch. CUDA events then time
that replay and include gaps within the event interval. This is not CUPTI
activity timing; compare arms only under the same selected timer. No dependency
was installed or runtime package changed for this alternative.

Two rounds randomize config
order and alternate arm order. The JSONL output retains every sample and each
arm's independently best measured configuration.

Useful GEMM work is `6 × owned_routes × H × I` FLOPs (two FC1 projections plus
FC2, two FLOPs per multiply-add). This excludes padding, activation,
quantization, route work, and invalid routes. The reported TFLOP/s is therefore
an effective useful-work metric, not measured hardware instruction throughput.

Representative operator arguments, after the parent assigns a free GPU:

```text
benchmark_local_ep.py --run-gpu --tokens 32,192,768,4096
benchmark_local_ep.py --run-gpu --tokens 768 --tiles 16,32,64,128 --rounds 3
benchmark_local_ep.py --run-gpu --tokens 768 --timer cuda-event-flush
```

CPU-only check, which cannot initialize CUDA:

```text
benchmark_local_ep.py --self-test
```

A later distributed benchmark must retain required implementation resets and
barriers, put the common device barrier immediately before each replay outside
the timer, measure every rank, and take MAX for each matched sample before
computing the median. This single-GPU script deliberately supplies no
distributed latency estimate. Tune combinations with K depth, DBO and batching
in the actual service before rejecting a kernel due to an isolated loss.

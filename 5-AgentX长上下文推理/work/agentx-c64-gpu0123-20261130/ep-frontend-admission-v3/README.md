# Native cooperative frontend admission operator gate V3

CPU-ready, uncompiled. No service installer. Candidate launch wrapper caps only
the native cooperative frontend at160 CTAs; native materializedFC1/FC2 launches
still receive original188. All CUDA kernel bodies, input pack, FP4/FP8 math,
deterministic per-route FC2 and fixed topk sum remain native. A route-output clear
executes every invocation, matching corrected deterministic EP behavior.

`generate.py` reproduces `candidate.py` from SHA-pinned native `__call__` using
exactly one grid replacement. The actual inherited native GPU kernel is not
copied or edited. `factory.py` dispatches only exact E64/H4096/I2048/topk6,
deterministicW4A8 groupedM128. Native and candidate have separate JIT/cache keys
and factory caches; all bindings are process-local explicit standalone changes.

Four-worker `gate.py` uses current vLLM `PyNcclCommunicator.reduce_scatterv`,
which enqueues four rooted Reduce calls under one group, matching native ragged
combine. It does not substitute padded torch.dist RS. Gloo is CPU control only.
It does not replay full AgRs dispatch: gathered BF16 inputs/routes are synthetic
same-seed global tensors with actual per-rank row vectors. This isolates the
previousRS→nextfrontend admission hypothesis, not full service scheduling.

Count vectors are mandatory evidence, not guessed. Supply JSON:

```
{
  "counts_a": [ACTUAL FOUR RANK COUNTS],
  "counts_b": [ACTUAL FOUR RANK COUNTS],
  "evidence": {
    "path": "/absolute/path/to/actual/observation.json",
    "sha256": "EXACT SHA256 OF THAT FILE",
    "actual_observed": true
  }
}
```

Each total must513..34304, each local0..8576. Existing trace annotation only has
rank totals for a host step; it cannot reconstruct per-ubatch per-rank row
vectors. No fictitious ready-to-run actual counts included.

Root stages source-only package under task4/work and, after all service/other
GPU tests are fully stopped, runs prepare then four-worker operator gate:

```bash
python3 -B /NEW/PACKAGE/prepare.py --counts /ACTUAL/COUNTS.json \
  --results /home/zoujiarui/aiinfra/task4/results/frontend-admission-UNIQUE
CUDA_VISIBLE_DEVICES=0,1,2,3 TASK4_RUNTIME=0 PYTHONDONTWRITEBYTECODE=1 \
  NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16 \
  /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -B \
  -m torch.distributed.run --standalone --nproc-per-node=4 \
  /NEW/PACKAGE/gate.py --run --counts /ACTUAL/COUNTS.json \
  --results /home/zoujiarui/aiinfra/task4/results/frontend-admission-UNIQUE
```

Requires188SM SM120; never GPU4–7, HTTP/model/checkpoint. Fresh result/rank dirs,
private per-rank caches. Root must supervise exact torchrun process group with
its normal timeout/identity/drain controls; gate does not stop/reset anything.
Full runtime compilation and NCCL admission are unverified until root executes.

Variants: serial188 (B waits A RS), overlap188 (B waits A whole experts),
overlap160 (same exact events, capped B/A frontend). Only one expert region
in flight at a time; A RS may overlap B expert region. Repeated variant order
alternates, CUDA events measure completeA+RS+B cycle. Outputs byte-compared to
fresh native deterministic same-pack oracle; ragged-RS output stable; guards and
NaN poison checked. Whole CUDA trace correlates B host submission→actual GPU
frontend and compares actual frontend start/extent against A Reduce extent.
An event before launch is never accepted as proof kernel started. Missing trace
correlation fails observation. Per-rank full traces/samples/errors/raw mismatches
retained. No synthetic operator timing presented as service TPS or10% guarantee.

Twenty-one CPU checks passed, zero GPU imports. V2 also executes the SHA-pinned
native factory AST with fake device/compiler leaves, verifies the native SiLU
constructor and subclass method inheritance, verifies separate native/candidate
cache domains and candidate compile-key namespace, rejects inherited B12X tuning
controls, asserts native phase MAC188 and exact M128 row capacity, and requires
actual traced frontend grids188/160 plus materialized FC1/FC2 grids376. It retains
per-round raw samples in samples.jsonl and initial mismatch tensors. This is CPU
binding evidence; CuTe DSL tracing/compilation remains a required GPU check.


V2 rejects inherited `B12X_*` controls except `B12X_COMPILE_CACHE_DIR` before
importing GPU packages. Use a clean root-owned launch environment; do not silently
reuse live service tuning. NCCL recipe must explicitly be Simple/16 channels.
`candidate.py` is byte-identical to V1; the only behavioral difference remains
the frontend cooperative grid cap. The gate changes add validation, not math.

CPU validation:

```bash
python3 -B -m unittest test_native_factory test_cpu -v
```


V3 fixes an observed parser-only failure from actual four-rank V2 execution.
PyTorch emits same-named CPU user_annotation and GPU gpu_user_annotation X spans;
only the CPU span may define launch ownership. V3 requires that category, runtime
or driver Launch call in its same pid/tid and time extent, and actual GPU kernel
correlation. Complete X and properly nested B/E CPU events are supported. No
External-id/time-only heuristic fallback was added. Actual frontend188/160 and
both materialized376 grids remain strict. Reduce overlap sums actual interval
union so idle gaps in the Reduce envelope receive no overlap credit.

All three variants' samples and medians are saved, then all three raw CUDA traces
are exported and hashed before parsing any trace. Parser errors for every variant
are retained after export. V1/V2 result/source directories remain untouched.
Candidate.py and factory.py are byte-identical to V2; GPU math/timing schedule and
numerical gate are unchanged. A compact fixture extracted read-only from all
four actual serial188 V2 traces preserves source path, bytes and SHA. Twenty-one
CPU tests pass, including true four-rank replay, duplicate GPU annotation, B/E,
missing correlation, wrong-thread ownership and malformed spans.

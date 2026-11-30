# SM120 varlen: B12X EP-off / DP4 / DSpark K3

Status: **inactive candidate**. No service, launcher, installed vLLM file, or
sitecustomize imports this overlay. No GPU correctness or performance result
has been produced for it. The earlier 0.32 candidate is retained unchanged.

## What changes

sm120_varlen_overlay_core.py exposes the existing SM120 DeepGEMM varlen path
in the worker process. It preserves the installed kernel, native-next-n gate,
metadata kernel, sparse indexer caller, and binary. K3 remains flattened into
next_n=1 rows, with request-owner indices; the existing scheduler pairs adjacent
rows of the same request into two-query atoms. This is **not native next_n=4**.

The overlay compiles only the audited builder's build method AST, replaces
one local branch, and wraps dispatch. It does not execute a replacement copy of
the complete indexer module or write patched source into site-packages.
All nonempty metadata and prefill handling remain from the selected version.

An empty decode partition inside a nonempty mixed batch requires one dummy
metadata row because sparse_attn_indexer already submits one dummy Q row.
The replacement branch uses preallocated buffers: context length 0,
zero block-table row, decode length 1, owner sentinel num_decodes, and zero
per-request decode lengths. Public num_decode_tokens remains 0. The whole-batch
num_tokens==0 early return is unchanged.

## Scope

Activation checks V4 indexer shape (64 heads, dimension 128, top-k 512), effective
FP8 indexer cache, CUDA SM120, DeepGEMM, B12X backend, **TP1 / DP4 / EP disabled**,
EPLB disabled, DCP=PCP=1, DSpark K3, and adaptive verification disabled.
EP-on is rejected. Other configurations use their original builder path after
installation; stock SM100 capability behavior is preserved.

Each profile pins audited source hashes. Source drift, an unexpected native K3
capability, or an existing wrapper on the two target functions causes an error.
The 0.33 and nightly profiles must use their own installed vLLM and DeepGEMM;
nightly has a changed logits_dtype ABI and must not receive an older binary.

## Candidate files

- sm120_varlen_overlay_core.py: explicit in-process overlay, no import-time action.
- sm120_varlen_b12x_ep0_k3_v033.py: separately pinned 0.33.0 backup profile.
- sm120_varlen_b12x_ep0_k3_nightly_be47189f3.py: separately pinned nightly profile.
- verify_varlen_overlay_cpu_contract.py: standard-library-only contract checks.

Run the CPU checks with system Python and -B. They import neither torch nor
vLLM; they validate configuration rejection, K3 owner pairing, ragged/padding
contracts, actual zero-query branch execution against lightweight buffer views,
nonempty/fallback dispatch, source drift rejection, and the real versions' build
AST compilation. They do not establish GPU numerical equivalence, graph replay
correctness, or an improvement in the 256-request task3 metric.

## Explicit future activation

Before activating, preserve a baseline run of the same engine and workload.
Use the matching profile's install(config) in each worker after device init
and before metadata-builder construction. The profile also exposes
Task3VarlenWorkerExtension.init_worker_extension for vLLM's worker-extension
hook; it calls install and logs the selected profile and hashes.

For nightly, make this research directory importable in the candidate process
and select:

    --worker-extension-cls sm120_varlen_b12x_ep0_k3_nightly_be47189f3.Task3VarlenWorkerExtension

For 0.33, select:

    --worker-extension-cls sm120_varlen_b12x_ep0_k3_v033.Task3VarlenWorkerExtension

Do not silently replace an already configured worker extension; integrate its
existing hook explicitly if one is present. No activation has been performed.
The worker should log use_flattening=True supports_varlen=True (next_n=4) for
the target indexer. Check output equivalence and graph behavior before accepting
a formal throughput score. Removing this worker extension from a later launch
restores the installed stock code because the overlay writes no runtime files.

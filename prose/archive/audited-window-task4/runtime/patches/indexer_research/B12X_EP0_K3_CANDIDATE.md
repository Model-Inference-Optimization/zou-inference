# SM120 Varlen Candidate: B12X EP0, DP4, K3

Status: inactive review candidate. The existing sm120_varlen_indexer.py and
shared vLLM environment are unchanged. No service, launch hook, or sitecustomize
imports this candidate.

## Dispatch

No CUDA kernel change is needed. The installed DeepGEMM exposes the SM120 paged
varlen kernel through its indices argument and constrains that ABI to next_n=1.
On SM120, stock vLLM does not enable native next_n=4, so DSpark K3 continues
through the flattened per-query path. The candidate only permits varlen
capability for DeepSeek V4 shape, FP8 indexer cache, TP1/DP4, EP disabled,
DCP/PCP1, DSpark K3 without adaptive verification.

For every nonempty request, upstream metadata expands its actual 1..4 query
rows in request order. It emits one owner id per row, per-row causal sequence
lengths, and the corresponding repeated block-table row. The existing SM120
scheduler pairs only adjacent rows with equal owners. A complete K3 step
becomes two two-query atoms; a three-row step becomes one pair plus one
singleton; ragged requests and short steps remain exact. Each top-k row keeps
its own causal length.

## Empty Decode Shape

When num_decode_tokens is zero but decode requests exist, upstream would
produce empty varlen metadata while sparse_attn_indexer makes a one-row dummy Q.
The in-memory source patch instead gives metadata a matching one-row
zero-context dummy: seq_lens [1,1] = 0, a zero block-table row, decode_lens [1]
= 1, and owner sentinel num_decodes. Valid owners are 0..num_decodes-1, so the
dummy cannot pair with a real row. The SM120 scheduler emits one-past sentinels
for all-zero context and performs no KV work; persistent top-k clamps by row
length and returns -1 for the empty row. The public num_decode_tokens remains
zero, so this dummy does not represent a model token.

For graph padding on nonempty batches, upstream owner ids use
num_reqs + token - actual_tokens and padded context lengths are zero. These
owners are unique and do not match real request ids; they remain singleton
no-work atoms. The CPU contract checks this shape and K3 pair mapping.

## Application Boundary

The candidate source patch matches the exact 0.32 installed indexer source
whose base SHA256 is recorded in sm120_varlen_b12x_ep0_k3.py. It transforms
source in memory only; it never writes an installed runtime. Review and apply
only to a task3-owned isolated vLLM source/runtime. Do not apply it to the shared
venv. The Python candidate requires the marker patch before capability opt-in
and checks hashes for unchanged metadata, top-k, DeepGEMM wrapper, and SM120
kernel sources. The native next_n gate remains untouched.

The CPU test checks configuration scope, four-query atomization, ragged K3,
graph-padding sentinels, and the B=1 zero-context dummy contract. It does not
prove GPU numerical equivalence, CUDA graph replay behavior, or performance.
Those remain required before activation or any score claim. vLLM 0.33 needs a
separate rebase and source audit.

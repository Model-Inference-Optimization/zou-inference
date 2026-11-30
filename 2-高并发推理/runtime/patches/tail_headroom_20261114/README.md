# Speculative tail headroom candidate

The accepted run ends at 112.5062 s after its last first token at 91.7383 s
(20.7679 s pure-decode tail). The phase run ends at 138.2763 s after its last
first token at 93.7401 s (44.5362 s tail). Of the 25.7700 s last-completion regression,
23.7682 s occurs after the final prefill. Full C128 traces only differ by about
1.5% per decode step. These facts prioritize tail execution, not prefill speed.

The current service capacity 132096 equals the request's prompt 131072 plus
1024 outputs. Scheduler.schedule clips num_new_tokens by
max_model_len - request.num_computed_tokens - 1. For computed frontiers
132092, 132093, 132094, this makes K3 queries 3, 2, 1 instead of 4.

The phase capture catalogue only accepts uniform-four target batches. A single
clipped query makes the batch nonuniform and eager; one rank selecting eager
makes all DP ranks eager, and the draft inherits that eager agreement.
The accepted configuration logs token-keyed varlen graphs with query bound 4,
so it can cover these shapes. A tail trace must confirm the actual prevalence.

The candidate adds exactly three temporary capacity positions:
--max-model-len 132099. The fixed request still uses min_tokens=max_tokens=1024
and prompt length 131072. The original sampling/stop path is unchanged.
No benchmark, corpus, time boundary, concurrency, prefix or output is changed.
The contract does not constrain the service's maximum capacity.

Source candidate.env.sh, then run this directory's launch_headroom.sh using
the parent's normal GPU/startup sequence. It is a task3-local launcher snapshot
with exactly one argument replacement; the shared launcher stays untouched.
Default dry-run remains 1 in the candidate configuration. The parent may compose
its next independently validated MoE extension before launching this snapshot.

CPU proof: python3 verify_cpu.py (stdlib only), then bash -n launch_headroom.sh.
Evidence executes AST-extracted real scheduler clipping, uniform-query detection,
descriptor compatibility, graph dispatch and benchmark payload generation.

Potential cost: capacity crosses a 256-token block boundary, so at most one
additional block per active request may be needed. No throughput improvement
is claimed before a GPU correctness canary, tail trace and complete formal run.
Check response counts and lengths; request max_tokens must remain 1024.

# Global mixed-prefill DBO consensus, guarded against padding

This is an inactive candidate for a fresh worker. Source candidate.env.sh only
after the parent selects a new service. It composes the packet / whole-decode /
stream-isolated FullTile extension. Installed vLLM source is never edited.

The pinned native DP consensus uses min(num_tokens_across_dp) against the
prefill threshold. A rank with <=128 K3 rows vetoes DBO even when three peers
prefill thousands of tokens. This candidate changes that one predicate using
the already synchronized vector; it adds no collective.

For the exact DP4 / TP1 / PP1 / EP4 / max-seqs32 / K3 / budget8192 scope:
- All ranks <=128 rows: keep whole decode (including variable-length decode).
- max>=256, every rank>=2, padded_rows<=1.4*real_rows: allow native DBO.
- Otherwise use native whole-batch dispatch.
- Native graph dispatch, splitting, empty-second-ubatch handling and zero-query
  sparse-attention correction remain responsible for execution.

The 1.4 density guard is inside the ideal 1.462 linear compute/communication
overlap bound of the saved mixed trace (compute 8104.75 ms, communication
3748.18 ms). It is a conservative hypothesis guard, not a measured speedup.
Example [4220,128,128,128] would inflate 4604 real rows to 16880 (3.67x), so
forcing DBO would be unreasonable. [4220,4220,4220,128] inflates only 1.32x,
passes this candidate and exercises a zero-query second microbatch on one rank.

verify_cpu.py executes the transformed real DP synchronization function on
CPU tensors for 236 rank/permutation cases. verify_zero_query_cpu.py executes
the native split and query-start-location helpers plus the reviewed sparse
zero-query dispatcher with CPU tensors. These are not GPU correctness gates.

Priority: defer this candidate until tail headroom is evaluated. The current
formal regression is overwhelmingly in the pure-decode tail, outside this
candidate's mixed-prefill scope. Do not combine it with headroom in the first
causal diagnosis. A future GPU canary must exercise three prefill ranks plus
one decode rank and compare outputs against the unsplit implementation.

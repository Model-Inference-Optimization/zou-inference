# DSpark context overflow

Inactive next-worker candidate for fixed K4 DeepSeek-V4-Flash-0731. Shared vLLM,
models and target hidden buffers stay unchanged. `install()` checks exact source
pins before wrapping DFlash `_prepare_graph_replay` in the current process only.

For FULL query graphs, preserve the original graph prefix and copy its rejection
state. In the eager overflow interval, retain each request's final 132 context
rows (SW128 plus the maximum four rejected draft rows), gather original positions
and layer slot mappings, and run the same context projection/cache insertion.
The graph prefix still executes afterwards in native order. No query/Markov
sampling code or graph shape changes. Other shapes/configurations fall back.

Scratch allocations are per call and recorded on the consuming stream; no mutable
pool crosses DBO lanes. Same-speculator concurrent host entry fails before target
mutation. This allocation-based first candidate may lose its compute savings to
allocation/gather overhead; that must be measured.

CPU verification covers an independent visibility oracle and AST-extracted native
control flow, prefix staging/rejection state, visible mock-cache values, immutable
target inputs and fallbacks. It does not establish GPU numerical/stream/cache
correctness or performance. Candidate has no service config and no auto-launch.

Before service use: qualify actual quantized context projections, actual KV cache
layout/observable slots, changed-input graphs, FULL→mixed→FULL, two private streams
and real four-rank ownership; compare actual draft IDs, not just acceptance rate.
A fresh candidate worker/config/phase directory and unchanged official bench
contract are required for any performance conclusion.

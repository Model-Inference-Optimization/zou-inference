# PP4 decode cohorts

Two explicit AsyncScheduler subclasses: ObservedAsyncScheduler is native schedule
plus bounded batch-count diagnostics; StaggeredAsyncScheduler adds at most16 complete
decode requests per scheduling step, while preserving native8576 prefill/input budget,
64 RUNNING capacity, speculative K4, four-step eligibility and PP broadcast ring.

Pinned AST modifies only the native RUNNING loop after existing eligibility/bounds
and zero-work tests. One per-call set tracks successful complete-decode commits; its
intersection with the current native schedule refunds priority-preempted requests.
No per-request/cohort state survives calls, so aborted/reused IDs carry no cap state.
Non-full decode queries and prefill stay on the original native path. No tensor math,
quantization, model weights, request tokens or worker state transition changes.

source.py is pure CPU. scheduler.py imports installed vLLM scheduler classes only.
The config scope rejects every topology except PP4TP1DP1/noEP/noDBO/K4/async,
maxseq64/maxbatches8576/maxlen327680. Changes outside those settings require review.

Both fresh configs reuse private PP001 compiler caches and PP002's reviewed848MiB
workspace capacity fix. Original PP002 remains untouched. Prepared launchers check
exactGPU0-3 and ports free, never stop or signal existing work. Parent owns all launches.

CPU gate executed56cases with actual native schedule/async counters/finish/output
settlement/rejection-rollback code, inertKV. Covers boundary1,15,16,17,31,32,63,64 plus
65thqueued; mixed4100prefill, partialprefillboundaries, finish/abort/reusedID, accept0..4,
pause, KVfailure, prioritypreemptionrefund and output-taildrain. It does not execute the
entire update_from_output or GPU PP ring. Actual CLI/config and scope constructor pass;
9unsupported config negatives each variant reject; CUDA init is prohibited.

scheduler-summary.json includes aggregate(prefill,decode)batch counts and first256step
count triplets; no IDs, tokens, model outputs or times. Writes first16steps and every128
steps, thus last127steps may not be persisted before abrupt stop. Native observe and
candidate include identical diagnostics. Throughput runs with diagnostics are labeled
screening; followupscore can omit instrumentation only after activation/coverage isproven.

No GPU/model/service/bench action performed during preparation. GPU correctness,
real ring cadence, graph replays and end-to-end performance remain unqualified.

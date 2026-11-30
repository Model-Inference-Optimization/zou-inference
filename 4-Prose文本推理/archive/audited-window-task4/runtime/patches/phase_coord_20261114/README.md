# task3 CPU phase-coordinated prefill candidate

Isolated source under task3 only. GPU-unqualified until the owner runs a canary.
No live service was modified, restarted or stopped to create/test this candidate.

## Mechanism

Second-wave traces show the four EP/DP ranks entering collectives at different
points. This candidate attempts to reduce how many separate decode iterations
are contaminated by sparse rank-local prefills. It collects demand snapshots
before `DPEngineCoreProc._process_engine_step`, using a four-process mmap/flock
CPU coordinator. All ranks see the same immutable decision for `(wave, step)`.

- Prefill demand on all four ranks: release immediately.
- Any pending-prefill rank without a running decode: release immediately.
- Sparse demand alongside active decodes: coalesce for at most two engine
  iterations (three ready ranks at most one iteration), then release.
- No demand: native decoding, with no model changes.
- Missing CPU peer: bounded timeout atomically commits an allow/native decision;
  a late peer sees that same result. The default rendezvous timeout is 3 ms.
  A nonblocking flock acquisition also has a bounded native fallback if a peer
  is suspended while holding the lock. No worker waits or extra GPU collectives.

Native `AsyncScheduler.schedule` is compiled from the pinned runtime. The
composition planner is not imported; native token budgeting and chunk limits
are unchanged. Only the prefill-deferral expression is extended so `prefill_capacity_bound` cannot locally override a global phase.
All native request IDs, cached-prefix lookup, KV allocation, K3 token lists,
stop rules and counter updates remain native. A no-decode local rank is never
emptied by this deferral. Native empty/dummy-forward handling is not patched.

The benchmark harness, C128 replenishment policy, work contract, GPU placement,
weights, K3 and worker extension are unchanged. Coordination changes service
scheduling and therefore TTFT and wall time; both still count normally.

## Files

`policy.py`, `coordinator.py`, `core_hook.py`, `scheduler.py`, `source.py` are the
implementation. `verify_cpu.py`, `cpu-evidence.json`, and `schedule.patch` contain
the CPU verification and reviewable scheduler diff.

## Verification performed

`/usr/bin/python3 -B .../phase_coord_20261114/verify_cpu.py`

162 full native/phase schedule pairs matched when released.
12 forced-defer cases preserved every existing decode and its K3 draft list,
retained the pending prefills, and made no prefill KV allocations. Four real
CPU processes agreed across 144 epochs, including ring rollover and wave reset.
A missing peer was bounded and the timeout decision was immutable. CPU timing
is a coordinator microbenchmark, not an inference speed result.

`bash .../phase_coord_20261114/launch.sh --dry-run`

The existing launcher remains responsible for checking permitted GPU/port
availability before a real run. Do not run this alongside another task3 service.

## Open GPU questions

CPU verification establishes accounting and protocol properties, not a speedup.
The first GPU canary must check that native async engine loop epochs remain
matched. `verify_async_epoch_cpu.py` also executed the four pinned native engine
methods with a two-entry async queue across four real CPU processes: 72 epochs
per rank, exactly one real/dummy forward per epoch, including idle local ranks,
zero-token schedules and queued-output drainage. Mock futures do not prove GPU
transport behavior. Inspect phase-coord stats for `timeout_native`/`epoch_native`/`lock_native`, worker
errors, and per-rank scheduling vectors. Repeated native fallbacks mean the
CPU rendezvous placement did not match the deployed async loop. Compare the
full wall-time result, including any TTFT added by coalescing. Prefill phase
alignment may still be inferior to removing padding from mixed execution;
these are complementary candidates, not interchangeable evidence.

## Async epoch review (pinned source)

For PP1+async, `VllmConfig.max_concurrent_batches` is 2. The native queue fills
one entry in its first call, then each core iteration schedules at most one new
batch and consumes the oldest result. A schedule with zero tokens, or draining
an old result without a new schedule, returns `model_executed=False`.
`DPEngineCoreProc.run_busy_loop` handles that outcome with its existing dummy
forward (unless globally idle/sleeping), then calls the existing global-state
check, which advances `step_counter`. The candidate hook runs once immediately
before the native `_process_engine_step`, outside queue/worker code. It never
inserts a model invocation, omits an existing one, or changes DP wave handling.

The CPU test executes those actual pinned methods with four processes and
mock futures, exercising different idle/zero-token patterns per rank. It is
positive control-flow evidence for the hook placement. It cannot prove that
a deployed worker or a custom CUDA extension honors the same epoch assumptions;
the next real-service canary must verify that before a formal result is accepted.

Timeout defaults are 3 ms, not 25 ms. Shared timeout decisions are immutable;
a process that cannot obtain the CPU lock by its deadline uses an explicitly
logged `lock_native` fallback without blocking any worker. Per-rank fallback
counts and `coord_wait_ns` are reported every 128 engine steps.

## Optional wall-clock cohort policy

Default behavior remains `TASK3_PHASE_POLICY=steps` with a two-epoch age cap.
The opt-in `TASK3_PHASE_POLICY=wall_cohort` uses `TASK3_PHASE_MAX_WAIT_MS`
(default 100; accepted range 0–1000). This is the prefill collection window,
not the 3 ms CPU rendezvous timeout. Set 500 explicitly to test a larger window.

The target collection age is
`cap × (global running decode requests / 128)^2 × (4 − pending rank count) / 3`.
Higher productive decode occupancy and a sparse pending mask support a larger
window. More ready ranks or a smaller decode backlog shorten it. All four
pending ranks release immediately, as does any pending rank with no running
decode. Real monotonic age bounds collection; native scheduling proceeds on
its next iteration after that bound, without sleeping the GPU for the window.
The policy changes scheduling, so added TTFT remains included in the score.

`verify_cohort_cpu.py` tested the wall policy and four-process agreement over
30 epochs. `wall-cohort-cpu-evidence.json` also includes a toy staggered-arrival
simulation: 80 arrivals led to 80 native mixed phases, 80 with step2, 27 with
a 100 ms wall cap and 20 with a 500 ms cap. This is policy-mechanism evidence,
not a measured inference improvement. Actual arrivals may still be too far
apart to coalesce. Per-rank log counters expose `prefill_phase_release`,
`prefill_phase_defer`, `pending_mask_N`, `released_pending_ranks`, and
`deferred_pending_ranks` every 128 epochs, so a run can reveal that directly.

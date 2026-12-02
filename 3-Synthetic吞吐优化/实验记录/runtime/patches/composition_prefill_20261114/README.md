# Composition-aware prefill admission for task3

This isolated candidate subclasses the native AsyncScheduler and replaces only
the pinned native Scheduler.schedule method. It retains AsyncScheduler output
placeholder bookkeeping, worker execution, request tokens, block allocation,
prefix lookup, and K3 speculative-token handling.

The CPU harness executes the pinned native and transformed schedule functions.
It pairs decode and prefill queue states, checks all decode rows are reserved
before prefill allocation, verifies cached-prefix accounting, pause/throttle
behavior, allocation failure, preemption quota refunds, age boost, and draining
the final one or two prompts. See cpu-evidence.json and schedule.patch.

For 8, 16, 24, and 28 already-running decode requests with a waiting prefill
queue, the policy's per-step prefill quotas are respectively 6144, 4096, 2048,
and 1024 rows from the 8192 row native capacity. It prioritizes the full
four-row K3 decode shape. Aged chunks and the final one or two pending prefills
receive bounded boosts to reduce starvation and tail latency.

The policy is scheduler-local. It introduces no new distributed collective.
The installed task3 mixed-consensus worker still makes the existing DP/DBO
decision from the synchronized token-count vector, so ranks can use native
padding and skip unsafe empty splits. EP remains in the existing collective
path with its existing per-rank token protocol.

Start with launch.sh --dry-run. The wrapper appends
--scheduler-cls composition_prefill_20261114.scheduler.CompositionPrefillScheduler
to the pinned task3 vLLM invocation. A real start requires launch.sh --execute;
it uses the existing task3 GPU4-7 and port-availability checks.

GPU correctness and throughput are not qualified by CPU evidence. The formal
benchmark must retain the task3 C128 workload contract and audit script.

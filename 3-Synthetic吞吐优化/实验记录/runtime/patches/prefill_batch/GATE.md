# B4 prefill capacity candidate

Fresh process only. Selected K4 TP1/DP4/EP4 with 32 sequences/rank, two DBO lanes, original decode graph catalogue/q5/160 rows, min-positive admission quota, 4096 short-prefill whole gate, 30s cohort policy.

Entrypoints:
- scheduler: `prefill_batch.scheduler.PrefillBatchScheduler`
- worker extension: `prefill_batch.extension.PrefillBatchWorkerExtension`

Root must explicitly retain the original best settings and set CLI `--max-num-batched-tokens 17152` plus its existing `TASK3_MAX_BATCHED_TOKENS=17152` alias. This package creates no production launch config and starts no service.

Capacity: local17152/global68608. Original 32768 gather installer call is wrapped before first installation and passes68608 into the native closure; 1GiB best-fit cache and lease ownership remain. Main transforms are source-pinned, exact-count function recompiles in original module globals. Alias repair covers eligible, ragged plan and capacity_choose. Original files are retained byte-for-byte.

CPU evidence `cpu-evidence-v2.json`: 2880 actual native scheduling cases (actual4100 inputs, quotas0–4, actual0 and conservative4 extra draft slots), 28 tail cases, 2500 quota rank cases, 22 ragged vectors, 20 configuration negatives, 4 four-process mmap/flock coordinator transactions, real transformed scheduler initializer with inert Async base, worker parent-order simulation and gather installer argument gates. CUDA uninitialized;444 original source files unchanged. Independent read-only audit found no binding blocker.

No GPU qualification, model-quality approval or throughput improvement is claimed. Before officialbench, root still needs actual four-rank activation, packet prepare/consumer/scratch extent checks across two-lane34304 and fallback68608 rows, allocator peak / KV budget, changedshape transitions and numerical/model-output gates. Larger input buffers and cold compile are startup changes. The previous `cpu-evidence.json` is an earlier passing test version without the four-process transactions; v2 is current.

No server/shared configuration, runtime source, model, service or GPU job is changed by creating this directory. Only root may run GPU0–3 gates;4–7 are outside this candidate scope.

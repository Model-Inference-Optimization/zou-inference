# Accepted AgentX: long-output decode and scheduling are the next diagnostic priority

2026-11-23. CPU-only completed-file analysis for the optimization loop. The current reserve2g parent has a complete accepted five-point AgentX profile; the root-owned continuation exclusively owns preparation, model switching, qualification and the new threads1 suite. This study did not run GPU queries, inference, profiler/API/probes, services, tests or create a validator, controller or model config. Frozen676/9 sources and task3/weights remain unchanged.

## Decision

After threads1 qualifies, prioritize a **matched long-output decode diagnostic** that separates target verification, draft execution and scheduler/CPU submission gaps, with actual per-rank shape/context and prefill overlap. The accepted C64 ledger contains a long output tail:20 requests with at least8192 output tokens constitute1.21% of formal requests but account for70.07% of output arriving after the cutoff. That tail is valid work, not a failed measurement. Keep the exact output targets, history, think time, primers, subagents and1200-second scoring rule.

The C32 route study found no waiting-versus-idle engine pair in115 guarded synchronized snapshots and provides no request-hash mapping into this final ledger. Keep routing unchanged while the thread comparison proceeds. These data do not establish a routing bug, identify a slow kernel, measure GPU utilization, or justify modifying the official workload.

The clean retained C64-only reference has1058.6133 window tokens/s, versus current1052.6917 (−0.5594%). Current median TPOT is slightly better64.803 versus65.329ms. Thus this research identifies a meaningful long-output diagnostic cohort, **not an established AgentX decode regression** against the clean reference. That reference is a single point and cannot replace a complete accepted historical five-point profile.

## Acceptance and exact workload identity

Run `candidate-cap128-reserve2g-20261123T014437Z-b9b6681e0665`, job `7744daffb8d3408a863baecc0a6a68de`, has4430 raw requests:3201 formal and1229 nonmeasured. All succeed, report known input/output/cache usage, finish at the exact output target and have no context overflow. All five points and eight official artifacts pass the existing pinned auditor. A fresh invocation of its read-only archive function in this research agrees with the saved root independent decision at05:13:50UTC. Request/usage acceptance is not full-model numerical equivalence or task-quality proof.

The preserved benchmark is `agentx-256k-v1`, continuous usage, dataset256k, concurrency1/4/8/32/64, seed42, greedy temperature0, exact output targets, thinking false, think_scale1. Warmup is10 requests per lane with1800-second timeout; formal duration1200s, drain300s, cooldown30s. Primers and subagents remain present. Upstream calls this a lightweight AgentX replay through xbench; these are the organization profile's replay metrics, not official AgentX task/harness quality scores.

- Profile SHA256: `ffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004`.
- Parameter SHA256: `38b4480c10f8f6aa85557d68d59b37eb73e0008190ec7531ae61624cda660ae8`.
- Trace asset SHA256: `e39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef`.
- AgentX TOML SHA256: `dbbafe3600433470fd15c3133c940ce66237d6dfc20be209c13624a830e89a7c`.
- Runner SHA256: `6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392`.
- Full-profile fingerprint: `c822e70be5e3844fc4b1f5dc2673cc476c81a1315475e6eb30e3e0b98fa192c1`.

## Complete five-point result

Window throughput is formal successful tokens received before cutoff divided by1200s. Complete-request throughput divides all formal successful output by first formal dispatch to last request completion and therefore includes drain. Neither may replace the other as the score.

| C | Formal / nonmeasured n | Window output tokens/s | Complete-request output/s | Warmup elapsed s | Drain s | Reported average concurrency | All HTTP inflight mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
|1|46 /11|38.8192|39.3700|64.044|0|0.3538|0.3488|
|4|96 /44|89.0333|90.5249|90.399|0|0.7524|0.7400|
|8|232 /88|136.2358|137.2178|134.752|4.969|1.6177|1.6152|
|32|1171 /367|739.8942|750.5247|463.908|73.520|26.3184|27.4131|
|64|1656 /719|1052.6917|1038.3932|860.505|254.752|59.3887|70.4668|

The reported average is exactly `sum(formal.e2e)/(last_formal_end-first_formal_dispatch)`. All-HTTP mean instead integrates raw request lifetimes clipped to each point's `[warmup_elapsed,warmup_elapsed+1200)` window. These are different denominators and not GPU utilization. Unlike Synthetic/Prose warmup, every AgentX nonmeasured request has drained before its point's formal window: overlap is0 for C32/C64, and no nonmeasured request begins during measurement.

Nominal concurrency is the replay's lane setting, not a fixed in-flight HTTP target. Main/subagent structure, trace think time and new session claims remain active. C32 has instantaneous HTTP counts0–44; C64 has0–94. The averages27.41 and70.47 cannot be interpreted as client underfill or over-admission solely against32/64. No seconds of an engine idle or GPU idle are measured by these client counts.

## C32/C64 token and tail accounting

| Metric | C32 | C64 |
|---|---:|---:|
| Formal input tokens |92,343,455|127,799,383|
| Reported cached input |85,303,552|118,002,944|
| Input minus reported cached |7,039,903|9,796,439|
| Token-weighted cache hit |92.3764%|92.3345%|
| Formal full output |955,808|1,510,604|
| Formal output received by cutoff |887,873|1,263,230|
| Output after cutoff |67,935|247,374|
| Fraction of full output at cutoff |92.8924%|83.6242%|
| Formal requests still alive at cutoff |41|78|
| First dispatch to last completion s |1273.520|1454.751|
| Nonmeasured input / cached |41,757,448 /30,768,384|81,338,596 /60,423,424|
| Nonmeasured input minus cached |10,989,064|20,915,172|

Input/cache counts are billed usage from completed requests. `input−cached` is a useful workload descriptor, not a validated newly arrived suffix length or exact GPU prefill work; it may include tokenizer/accounting/block effects. The raw ledger has no per-request local-versus-external cache split. External restore volume cannot be inferred as zero or computed by subtraction. Nonmeasured volumes are preserved separately and excluded from the formal score.

The final accepted C64 point has longer drain and lower cutoff fraction than C32, while its window score is42.28% higher. Its formal request count rises41.42%, mean input decreases2.14% and mean output increases11.76%. Different request/session populations mean this is not a controlled scalability experiment. In particular, C64 complete-request output/s is lower than its window metric because its denominator includes254.75 seconds of drain; this is consistent accounting, not an error.

## Latency and output distribution

| Formal metric | C32 | C64 |
|---|---:|---:|
| TTFT P50 /P95 /P99 s |3.454 /7.696 /15.332|4.061 /12.546 /19.348|
| TPOT P50 /P95 /P99 ms/token |32.432 /94.396 /173.439|64.803 /150.343 /307.890|
| E2E P50 /P95 /P99 s |18.474 /81.320 /184.812|29.219 /168.895 /382.157|
| Maximum E2E s |452.920|1113.386|
| Input P50 /P95 /max tokens |58,639 /215,886 /254,796|66,799.5 /195,134.25 /254,158|
| Input-minus-cache P50 /P95 /max |2127 /26,253 /187,216|2319.5 /23,902.25 /194,894|
| Output P50 /P95 /max |381 /3083 /22,464|360 /3167.5 /59,903|

TPOT is `(last_content−first_content)/(completion_tokens−1)` for outputs>1. These HTTP/chunk observations include serving, scheduling, delivery and chunk effects; short outputs can show extremely small or unstable values. Evidence retains a separate outputs≥8 TPOT distribution. Chunk ITL is not exact per-token device time.

Formal mean E2E is28.623s C32 and52.171s C64. Their mean content spans after first content are24.517 and47.199s, respectively; mean TTFT rises0.853s while mean content span rises22.682s. Content span constitutes85.66%/90.47% of summed formal request residence, supporting decode/scheduling investigation. This is a request-residence identity, not a GPU critical-path fraction or a causal decomposition of the concurrency change. Mean response-header timing is2.128/2.353s and first-content-after-headers1.967/2.595s; headers do not isolate network latency.

| Output bin | C32 n | C32 full /cutoff output | C64 n | C64 full /cutoff output |
|---|---:|---:|---:|---:|
| <8 |7|32 /32|5|23 /23|
|8–127|182|16,074 /15,635|267|23,849 /23,591|
|128–511|539|160,338 /158,074|776|216,789 /214,167|
|512–2047|350|339,018 /332,833|483|473,155 /456,136|
|2048–8191|83|313,001 /280,977|105|432,001 /377,868|
|≥8192|10|127,345 /100,322|20|364,787 /191,445|

Outputs≥2048 are93/125 requests,7.94%/7.55% of C32/C64 formal requests, but contribute46.07%/52.75% of full output and86.92%/91.96% of after-cutoff output. Outputs≥8192 contribute39.78%/70.07% of tails. This identifies an important diagnostic cohort. It does not imply those targets should be capped, their turns dropped or their after-cutoff tokens scored differently.

The independent assistance uses a different, clearly labeled disjoint threshold:63 C64 requests with output>4096 contribute85.01% of the tail. Its top three E2E requests have output targets59725/59903/52108 and E2E1113.386/1032.813/1006.877s; together their128673 after-cutoff tokens are52.02% of the tail. They are subrequests in one raw session family. These are request-count/output summaries, not a semantic quality judgment or a verified mapping to the router events.

## Main/subagent and session structure

| Point /role | n | Input mean | Output mean | Reported cache hit | Window output | TTFT P50 /P95 s | TPOT P50 /P95 ms | E2E P95 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C32 main |427|130551.9|1262.4|95.7813%|481570|4.183 /7.312|30.572 /89.975|115.215|
| C32 sub |744|49190.6|560.2|87.1900%|406303|3.092 /7.881|34.120 /94.949|59.303|
| C64 main |607|118068.3|1153.5|95.2592%|625623|4.579 /14.567|57.123 /154.446|220.743|
| C64 sub |1049|53510.0|772.6|88.6004%|637607|3.718 /9.237|68.984 /148.373|118.555|

Main requests have longer histories and higher reported reuse; subagent requests supply63.54%/63.35% of request count but45.76%/50.47% of cutoff output. Main/sub mean input-minus-cache is5508/6301 at C32 and5597/6100 at C64. A long prompt is therefore not equivalent to an equally long fresh prefill. Conversely, small average new-input counts do not remove the cost of long-history decode.

Raw tags encode main/sub roles, not task scenarios. No separate semantic scenario, user/assistant message role, actual GPU prefill phase, external-cache count or router request hash is recorded. The ledger has105/155 distinct session strings,38/73 distinct prefixes before `#`, and37/66 main session strings. These are descriptive identifier counts, not an assertion of that many independent semantic tasks, active lanes or cache identities. Session claim values and turns are retained in evidence; median turn is13/11 and max179/175. Each `(session,turn,target_osl)` is unique within the current C32/C64 formal point, but cross-run pairing and joins to service hashes remain unverified.

Nonmeasured C32 is47 primer +269 warmup-main +51 warmup-sub; C64 is79 +552 +88. Their outputs are each one token and all succeed. Do not silently drop these requests or count their large input/cache volumes as formal work.

## Input/prefill proxies and within-point variation

| Billed input range | C32 n | C64 n | C32 TPOT P50 ms | C64 TPOT P50 ms | C32 /C64 E2E P95 s |
|---|---:|---:|---:|---:|---:|
|<32768|308|372|32.085|68.796|57.777 /124.976|
|32768–65535|312|448|38.955|69.761|62.297 /109.634|
|65536–131071|335|571|31.117|62.969|85.223 /172.865|
|131072–196607|130|183|28.414|55.797|164.563 /323.288|
|196608–262143|86|82|29.692|63.310|158.941 /314.465|

The faster median TPOT in some longer-input bins cannot establish cheaper long-context compute: output length, role, cache, batch shapes and trace mix differ. Matching those dimensions is necessary before changing a context-cost model.

Input-minus-cache<4096 covers864/1171 (73.78%) C32 and1175/1656 (70.95%) C64 requests. Large misses≥65536 occur in11/20 requests, with TTFT P95≈24.94/27.34s. These are useful prefill/miss cohorts; they do not prove that another rank held a reusable prefix or that a cache policy should be globally discounted.

Within C64, dispatch-quartile median TPOT is39.83/81.22/76.24/65.59ms across successive300-second dispatch cohorts; their mean billed input and output lengths also change. Cutoff-output counts attributed to those dispatch cohorts are288951/435609/290063/248607, not token-production bins by time. The run is nonstationary; isolated timestamp averages or a single sampled batch cannot represent all1200s.

## Relation to prior routing, speculative and operator research

The earlier C32 route cohort has1165 service-side requests selected by an estimated UTC window, whereas the final formal ledger has1171. No verified bench-ID/router-hash join exists. Its actual local/external feedback, per-rank prompts, cache misses and residency must remain separate; its zero external count cannot be assigned to these1171 or to C64. Final output distributions supply context, not retroactive per-rank TPOT values.

That service study found most per-rank residence differences after the first token and no waiting/other-engine-idle pair in its guarded115 synchronized ticks. This supports measuring decode-history cost and stage timing before changing router priors. It does not exclude short holes or misroutes. Preserve prefix affinity; do not force equal request counts or reinterpret logical KV as physical-memory margin.

The completed Synthetic/Prose speculative study found acceptance close to historical high but lower drafted/accepted throughput. It supplies a compatible diagnostic direction, not AgentX speculative statistics. No acceptance or K recommendation for AgentX follows from subtracting these populations. Keep K4 while measuring actual target/draft stages under the accepted workload.

Existing attention parallel-footer and FC2 omitted-origin candidates remain independent GPU qualification priorities already documented elsewhere. The indexer cap study proves dense prefill shape effects but pure decode uses the paged scorer. It cannot explain this AgentX TPOT by a dense-prefill threshold alone. Retain source/numerical/stream/long-context qualifications and exact-shape full-call timing before model screens; do not multiply isolated kernel speedups by assumed call counts or sum overlapping kernels into a critical-path gain.

## Retained historical reference and contract limits

The clean reference is `candidate-012-compact-fc1-ragged-indexer-20261121T080219Z-2e299226467c/agentx-c64-operator-combination-retry`, job `0c4e9c4a21454394ae185896731ddde4`. Its older accounting receipt predates the modern `passed` field. This research separately invokes the **existing pinned auditor's read-only archive function** on its eight complete artifacts; every current archive check passes, including all formal/nonmeasured successes, exact targets, manifest, cache isolation and raw window/full accounting. This establishes a clean one-point observation, not five-point profile completion.

The full benchmark dictionaries differ: the reference selects concurrency64 only, with resulting parameter hash/fingerprint and concurrency override differences. The existing auditor's `comparable_contract` removes only concurrency selection and its derived fields; all remaining knobs, profile SHA, runner and assets match exactly. Its `compare` marks C64 eligible for same-point descriptive comparison and C1/C4/C8/C32 ineligible because absent. Current fingerprint is `c822e70be5e3844fc4b1f5dc2673cc476c81a1315475e6eb30e3e0b98fa192c1`; reference is `b3a526e5d34e1bf82eb7ce809109783a0165ca1f6cdae6034784a526442c8716`.

| C64 metric | Current accepted five-point run | Clean historical C64-only |
|---|---:|---:|
| Formal /nonmeasured n |1656 /719|1637 /719|
| Main /sub n |607 /1049|607 /1030|
| Full output tokens |1510604|1510863|
| Cutoff output tokens |1263230|1270336|
| After-cutoff output |247374|240527|
| Window output tokens/s |1052.6917|1058.6133|
| Complete-request tokens/s |1038.3932|1067.2713|
| Drain s |254.7522|215.6327|
| Cache hit |92.3345%|92.5082%|
| TTFT P50 /P95 s |4.061 /12.546|3.776 /9.157|
| TPOT P50 /P95 ms |64.803 /150.343|65.329 /162.068|
| E2E P50 /P95 s |29.219 /168.895|28.950 /174.300|

The current window difference is−7106 tokens. Full output differs by−259 and tail increases6847, an exact identity rather than causal separation of network/scheduler/compute costs. Complete-request throughput is2.706% lower, while median TPOT and P95 E2E are lower; the distributions do not establish an across-the-board slowdown. Different runtime/config/transport/resource history and request progress remain confounders. There is one observation per run and no significance estimate.

The examined full-profile historical66d AgentX attempt has an invalid C64 (3488 errors); earlier cap128/qnorm attempts and retries are partial/failed or have erroneous points in the retained evidence. They are excluded from accepted performance comparison, with no point splicing. No earlier accepted five-point, exact-contract relevant AgentX baseline was established within this bounded reference review. This is not a complete organization-record search or a current SOTA claim.

## Next bounded measurement

1. Complete the root-owned fresh threads1 qualification and full official suite, preserving this accepted parent intact. Compare whole accepted profiles under the exact benchmark identities; do not stitch C32/C64 from different generations.
2. If the long-output tail and TPOT remain, reuse a compatible bounded diagnostic entry at matched cached-prefix contexts32K/128K/256K, fixed actual new suffix and output targets, target/draft stage attribution, per-rank verifier shapes and CPU submission gaps. Include long-output and large-cache-miss cohorts separately while preserving cache/history quality. Establish tracing-entry compatibility before invoking it; the current source research found schema/path/attribution gaps in old tooling.
3. Prioritize a verified device path if matched target/draft GPU duration grows; prioritize CPU/scheduling if device duration is stable and gaps grow; inspect batching/routing only with actual queue/cache-preserving alternative-rank evidence. A numerical/gate failure is a concrete repair task, not a reason to erase evidence or relax tolerances.

This document does not create or invoke that diagnostic. No complete current organization record/authority confirms SOTA, so it creates no HTML report.

## Reproducibility

Server evidence: `/home/zoujiarui/aiinfra/task4/work/agentx-accepted-perf-20261123/`, with bounded exact copies of the eight artifacts, terminal, manifest, prior accounting, root audit and existing auditor source. Fresh read-only auditor output is `fresh-existing-auditor.json`. No prompt/token payload, provider credentials or browser session was read.

- Analysis script `work/analyze_agentx_accepted_perf_20261123.py`: SHA256 `718bbb99398244797d5b6cb180509977e34ff83ea98cdb784ccec3bc362dce45`.
- Existing pinned auditor source `scripts/audit_full_benchmark_suite.py`: `db52118addf225053cdd809a75f7d53e518b0addbb03ee0708057ce8d2fc12b1`.
- `analysis.json`: `9a50e2a3c22f84e1ba2798a698372c9f19c77f8aa2f8cae65eedd0591b71b28c`; identical local copy `work/AGENTX_ACCEPTED_PERFORMANCE_EVIDENCE_20261123.json`.
- `input-manifest.json`: `e5c3d203e26836767263c23e46234eef229b9457e7039990f44bede91890b2fd`.
- Official raw requests: `a7ac7b765db9bf64707890f3731b7c18aa65a749a1994c29a8d6e5c5a2e26360`; runner JSON `2324fb26b3d68241d0875aa593afe01ce4730f2319d3955ff3f225766377d154`.
- CPU unit `task4-agentx-accepted-perf-cpu-20261123`, invocation `d47ce9fb344f4699b8b6f36c4d9f25bc`, exit0, runtime383ms/CPU382ms, task4-codex.slice, AllowedCPUs/taskset96–191, CPUQuota100%, MemoryMax2G, MemorySwapMax0. Unit log `work/agentx-accepted-perf-cpu-unit-20261123.log`.
- Current/read-only reference auditor comparison: `reference-pinned-audit.json` in the same evidence directory, SHA256 `1b886464300497626ba24d30541496d4e947865e67e0c55bd04aa6e04a7d2665`. Unit `task4-agentx-reference-archive-cpu-20261123`, invocation `dab1d8c2a84d4d1a9844afe3b577d146`, exit0, runtime/CPU113ms under the same limits.
- Independent current/reference raw arithmetic and exact captured inputs: `work/agentx-accepted-raw-assist-20261123T052008173385Z/analysis.json`, SHA256 `950af94d67f0aeba91fdcce6071bd4311e3078719e0808ffc29b7056c905533e`; manifest `e9755b7b4a02a7d749dd771c52e2faaee76e00e4e299ee876fab3c8d57ef1d8d`. Its script SHA256 `e88682a204cd2af2123b8ed8937b70e0179984597916e06ef26e8172cda54f61`, runtime184ms under the same limits. Local explanation `work/AGENTX_ACCEPTED_RAW_ASSIST_20261123.md`.

All new server writes stay under task4 work/docs. Existing raw artifacts, frozen packages, configs and control receipts remain unchanged. No invalid historical point is used as a baseline here.

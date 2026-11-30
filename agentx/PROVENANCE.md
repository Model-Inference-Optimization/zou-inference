# AgentX publication audit

2026-11-30. Read-only server source and retained evidence analysis. No GPU/service/benchmark/install/server writes. No weights copied locally. Root owns publication.

## Verified scores

Current best retained **AgentX-256K C64 /1200s window** is **1379.4208333333333 output tok/s**, run `agentx-peak006-prefillinterval8-sharedadmission6144-20261127/agentx-all-levels-historical`, job `ce776c766c004b8e9d6c50615295ecd5`. Formal2047success/1HTTP502; warmup0fail. Raw successful window output1655305/1200; full output1847342, full-request throughput1332.8131589203222. Cache weighted90.28858344524691%. All8artifact SHA verified. This is a failed-request-containing historical peak, not a zero-failure accepted profile.

Same-profile higher zero-formal-failure C64 point exists: `agentx-peak006-prefillinterval8-prefilltail6144-u87-20261127`,1315.7533333333333window/1276.7936244807295complete,1911success/0formal failures, **1nonmeasured failure**; its C32 also1HTTP502. Do not call this a fully clean profile.

Complete accepted five-level baseline remains `candidate-cap128-reserve2g-20261123T014437Z-b9b6681e0665/agentx-all-levels`, job7744daffb8d3408a863baecc0a6a68de. C64=1052.6916666666666window/1038.3932076598708complete,1656success/0formal/0warmup failures. All5points formal/nonmeasured succeed; all8artifact SHA verified. It is the complete accepted baseline, not highest C64-only zero-failure observation.

Scanned347bounded result/summary records under task4/task7 results. task7 many runs use600s and continuous_usagefalse, leaving cutoff window unknown; those are not silently ranked by complete throughput against this1200s contract. Some path names contain agentx while their actual profile isSynthetic/Prose; filter actualprofile before ranking. No newer comparable higher known1200sAgentX window found in this bounded scan.

## Identity and configuration

Model only official DeepSeek-V4-Flash-0731; four RTXPRO6000Blackwell96GB. Native nightly vLLM be47189f3, TP1/DP4/EP4/PP1, DSparkK4greedydraft, B12XMoE, FP8KV/indexer, block256,maxseq32/maxbatched8576,memory0.88,96GiBnativehostKV, DBO256/256, FULL_DECODE_ONLYgraphs upto160tokens, NCCLSimple16channels. Peakselection scheduler is `task4_agentx_shared_prefill_6144.SharedPrefill6144Scheduler`, prefillinterval8/cacheawarewindow32/prefixretention4096/longthreshold4096,2GiBextra transientreserve and indexer-callcap worker.

Originalconfig/effectiveconfig retains physical4–7. **Do not run this configuration on the current rented host**:4–7 belong to user, root only0–3. Publication needs explicit configurable four-card mapping and idle check in detached checkout/container, preserving evidence bytes.

AgentX lightweight upstreamxbenchreplay, not official task-quality harness score. AlllevelsC1/4/8/32/64, seed42, exactoutput, thinkingfalse/temp0/thinkscale1, primer+subagents+recordedhistory;10warmuprequests/lane with1800stimeout;1200sformal/300sdrain/30scooldown. Not a zero-cache benchmark. Input/output vary withtraces,cache actualusage.

ProfileSHAffaee4ffce903607faa750dd8d0ab93657395e6f12d8d8fe6e04fe517828d004; runnerSHA6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392; traceSHAe39cd2ff3eba21d4a3664be51da743ac3d2149a1933898cafc7bfeac8147eeef; TOMLSHAdbbafe3600433470fd15c3133c940ce66237d6dfc20be209c13624a830e89a7c; parameterSHA38b4480c10f8f6aa85557d68d59b37eb73e0008190ec7531ae61624cda660ae8; fingerprintc822e70be5e3844fc4b1f5dc2673cc476c81a1315475e6eb30e3e0b98fa192c1.

## Source boundary being prepared

Actual startup is candidate workload-router sitecustomize → reference_bootstrap → B12X/FP8/DBO overlays + workload router. Worker `AgentXTransientReserveWorkerExtension` → `IndexerCallCapWorkerExtension` → `BalancedK4PacketWorkerExtension` → existing K4/phase/execution/ragged/workspace/MoEgraph hooks. Scheduler imports shared-prefill6144 → shared-prefill-admission → shared-running-prefill → decode-prefill-cadence guard → underlying pinned native schedule. Source launch config alone is insufficient.

`runtime/serving/` and `docs/private-handoff/` are explicitly excluded. Existing benchmark controllers import private auth from another file: publish controller source only after parameterizing credentials, never copy credential data. Originalprofile/runnerassets live on remote bench service account `/home/gyr/inferoptim-bench`, not automatically available to this rental account. An exact standalone bench requires obtaining those exact source/assets or exposing the existing authorized bench service contract; do not fabricate a compatible runner.

## Delivered manifest and source validation

`/tmp/agentx-sota-files.json`:538files65,933,927bytes, exact serverpath/publishpath/bytes/SHA256/reason. It includes the complete conservative selected K4base source/pin/test closure plus exact AgentX worker, workload router, scheduler chain, cadence observer, source tests, original archive auditor/controllers, service configs and original8artifacts for peak,1315alternative and acceptedreference. No model weights, virtualweights,venv,caches,binaries,credentialfiles or PTdiagnosticpayloads included. Largest43.47MBK4transportgateJSON remains belowGitHub100MiB.

All resolved local static imports (including relative imports) exist in selected publication files. Common credential-format scan over538selected files found no hit; this is a boundedpatterncheck, not proof no arbitrary secretformat exists. Sourcecode mentioning privateauthpath is not privatecredentialdata: controllers are archived source and explicitly need parameterization before external use. `runtime/serving`/private-handoff remain excluded.

Peak service-lock15sourcehashes still match currentfiles exactly; acceptedreference653lockedsourcehashes also allmatch. Fullmanifest captures current bytes; peak lock covers only15sources and should not be described as exhaustive historicalbyteproof. C128basepatchsource hashes often differ fromtask3because task4relocation, so do not simply pointat c128runtimewithout checking andpreserving task4specificsources.

Original launch_candidate.py also writes task4/docs/state.json and pinsGPU4–7, has systemd/ownership assumptions in measurement controller. **Do not use the old launcher as the externalentrypoint** or run it here. Newdetachedcanonicalcontainer tools nowdelivered at `/tmp/agentx-publish-tools/`:Dockerfile inheritsfixedC128runtime;launch.py reads exacteffectiveconfig/defaultdryrun andonly explicitexecute incanonicalDocker withreadonlymodel/exactversions/exactly4unusedGPUs;bench_remote.py usesoperatorenvcredentials/existingbench/full5orC64selector/defaultdryrun. Sourcebytes/pinsunchanged, newlaunchneverupdatesdocs/stateorinvokesoldscript. UserREADMEhasdirectbuild/run/remotecommands.

6CPUgroupspassed. Newverifyarchive+actualplanwere executedread-onlyviastdin againstserverdetachedcheckout `/home/zoujiarui/zou-inference/agentx`:538manifestfiles,15lockeddependenciesallverified,0deferrednativechecks. Newremoteclientcontract/accountingwasrunreadonlyagainstall3actualrawledgers:peakfail/alternativewarmupfail/acceptedcleanremaincorrect. Evidence `/tmp/agentx-publish-tools/{cpu-evidence.json,readonly-archive-dryrun.json,readonly-accounting.json}`. NoDockerbuild/GPU/service/benchmark/networksubmission/serverwritesperformed. Thussource/archiveandCPUcontrolflowareverified;realcontainerbuild/GPUportabilityremainunverified.

Two copiedC128optional folders `nonadaptive_varlen_k4_20261115` and `tail_headroom_20261114` are absent under task4; current staticimports resolve withoutthem. Runtime FC1 gate is present at `references/materialized-fc1-gate.json`, task4's loader-relativepath is retained. UnusedconfigC128gatepath absent butfeatureflag0; do notenableitwithoutits source/evidence. `missing_optional_or_followup` records these omissionsratherthancreatingfakefiles.

Evidence locally: `/tmp/agentx-selected-accounting.json`, `/tmp/agentx-selected-sources.json`, `/tmp/agentx-active-source.json`, `/tmp/agentx-runtime-closure.json`, `/tmp/agentx-formal-scan.json`, `/tmp/agentx-historical-source-audit.json`, `/tmp/agentx-publish-closure-check.json`. Public README draft `/tmp/agentx-sota-README.md` distinguishesfailedpeak/stablebaseline,exactcontract,andremainingdeployment/benchassetrequirements.

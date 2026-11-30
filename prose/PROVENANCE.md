# Prose SOTA source audit — in progress

Read-only task4/task7 audit, 2026-11-30. No GPU/service/benchmark/installation or server changes. No keys, model weights, or full source tree copied to Mac.

## Verified two metric records

| Record | C | Metric | Result | Success | Cache/cutoff evidence |
|---|---:|---|---:|---:|---|
| task7 `results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1` | 64 | official `agg.output_tps`, complete request cohort incl drain | **762.3425404310871 tok/s** |323/323;64nonmeasured also0errors|cacheunknown0/323known; windowunknown59/323cutoffcounts|
| task4 `results/candidate-next-operators-20261121T092213Z-66d32168d14c/prose-all-levels` |64|official120s `agg.output_tps_window`|**542.7916666666666 tok/s**|261/261formal;85/85nonmeasured|allusage/cutoffknown;71.26376334% tokenweightedcache|

These are different records. Do not call762.34 a120swindow or zero-cache result. Task7best formal output95238 divided by124.92809327700002s =762.3425404310871. Formal dispatch first39.400206134s, last end164.32829941100002s; runner drain_elapsed14.3283s refers configured cutoff while cohort startsafter30swarmup. 323actualinputrange302..48704;output141..1800;alloutputexacttotarget.64warmuprequests also succeeded. Resultvalidtrue;job82ad8c1d27284a21873a638ba5bccefe. Averageconcurrency52.5191 despiteC64client cap.

Task4window65135cutofftokens/120=542.7916667;complete75125/128.59314798=584.2068662. Cached2281984/input3202166=.7126376334;all17pointchecks passed. Full3profile candidate laterOOMed AgentXC64, so entire configuration is NOT an all-suite zero-failure baseline. Prose's own fivepoints fullypassed; preserve AgentXfailure-diagnosis.json for context.

## Task7 best exact software path

`work/dspark-sweep/k2-batch-sharded.sh` → `scripts/start-baseline.sh` with `--moe-backend b12x --enable-batch-sharded-sampling --speculative-config '{"method":"dspark","num_speculative_tokens":2}'`. Service log confirmsall4TPworkers useDSpark sequential batch-sharded sampling. TP4/PP1/DP1, vLLM0.34.0;officialDeepSeek-V4-Flash-0731;defaultmax_seq1048576,FP8modelquant,KVauto,chunkedprefill,prefixcaching.

Runtime venv `task7/runtime/vllm-0.34.0-managed`. packageMETADATA:torch2.14.0+cu130,FlashInfer0.7.3,Triton3.8.0. B12X here is NOT separateB12X1.5.1: a1727byteb12x/__init__.pycompatibilityshim loads FlashInfer0.7.3 `experimental/b12x` and aliasesmoduleimports. Publishthisshim andpinFlashInfer, do not useC128B12Xrecipe as ifequivalent.

Read-only RECORDaudit3604vLLMPythonfiles foundonechangedfile only: `vllm/models/deepseek_v4/nvidia/flashinfer_sparse.py`,originalSHA29a01318054fadbe9bf0764fc3c7fe0dcfd202134f9d97dad96202290115a01f,installedSHAd5721a284bd7ebd9c5478813de32659d95759916dacfecec9594eb9f9e57c5c8. Exactdiff is workspaceconstant128→512MiB. Stocksecondvenvfilematchesoriginal. FlashInferRECORD10885sourcefileshasno relevantdrift (onlyunrelatedrootbuild_backend.py collision). This supports sourcepatch+stockdependencyinstallation withoutvenvcopy.

Originalstartscriptreads`runtime/bench-model-key`,originalbench_remotereads`评测使用.md`for BENCH_API_TOKENandBENCH_URL, optionallytunnellog. Neverpublishthosecredentialfilesorrawtunnellogs. Publicwrappermustacceptenvironmentcredentials/URLs;do notcopyactualkeycontents. OriginalscriptphysicalGPU4–7 mustnotberunincurrentsession.

## Shared benchmark identity

Proseprofilesha6f0866116544c8504fb9d3ade43a29854172a2a21af660d24b0c70212b363af0;asset`prose/suite.jsonl`SHA51a9a7fbc18ce21a79ac0bf197ca5a268ef7811f354fbb3979355ade28b33f6c;runnerSHA6a60e58c39762baec885e394e8648ee6ebb18fa82d868888c4eb8ab9b9c39392. C64seed42,warmup30s,measurement120s,drain120s,cooldown10s,exactoutput,temperature0,thinkingfalse. Task7requests do notcontinuoususage,task4explicitcontinuoususage true;theirparametersSHA/fingerprint differaccordingly.

No localcopyofexactorganizationrunner/profile/assetsfoundunder task4references or task7source. Root is coordinating shared bench source closure; absence cannotbereplacedwithsettingsJSON. Results/config.toml areanexecutionrecord,nottherunner implementation/data. Need pinnedcommonbench sourceanddata orhonestlydocumentremoteofficialAPIdependency.

## Task4 auditable-window source

`effective-config.json`containsfullargv/environmentandprovenance628sourceSHA;all628currentfiles existandhashmatch. Configentry `configs/candidate-next-operators-20261121T092213Z-66d32168d14c.json`;launcher `scripts/launch_candidate.py` updatesdocs/stateanduses4–7 so archivalonly. Extension `task4_operator_next.extension.OperatorWorkerExtension`,startup`runtime/candidates/workload_router/sitecustomize.py`→task4_workload_entry→runtime/reference_bootstrap.py;underlyingtask3nightlyvenv. Additionaltask4patches includeindexercallcap/ragged,FC1schedule,attentionnative_loadC++headers,packetvector,FC2metadata,workloadrouter. Sourceprovenancegivesclosure;donotpublishonlytheextension.

## Delivered publication material

`/tmp/prose-sota-files.json` now contains890files/22,076,582bytes: exact besttask7launcher,shimandworkspacepatch/stockreference/packageRECORD,rawbestrun+near-repeat,task4auditedwindowfullsourceimport/pin/gateclosureandrawrecords/failureprovenance. No weights,venv,cache,credentialfilesorcompiledbinaries. Originalsourcebytesmaycontainlegacyprivatecredentialpathnamesbutnotcredentialcontents;runonlypublictools.

`/tmp/prose-publish-tools/` contains4concretetools: prepare_runtime.py(check/applyonlydedicatedvenv;noGPU),serve.sh(defaultdryrun/explicitexecute;selectedfourphysicalGPUs;loopback;nostop),bench_remote.py(defaultlocaldryrun,pinnedprofile/runner/assets,credentialenv)andaudit_result.py(stdlibrawaccounting). README `/tmp/prose-sota-README.md` givesexactinstallationandusage. Toolssyntaxandlocalbenchdryrunpassed;read-onlyrawaudit recomputed323success/95238outputs/124.928093277s/762.3425404310871. No install,GPUorbenchmarkwasrun. Runtimeinstallation/publicserviceportabilityremainsunverified.

Exactorganizationrunner/assetsarestillnotavailableinthisaccount'stask4/task7source;publicbenchclientdocumentsremoteofficialAPIdependencyexplicitly.Rootmayprovidesharedcommonsourceafterseparateprovenanceverification.

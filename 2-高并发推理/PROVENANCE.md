# C128 SOTA publication audit

2026-11-30, read-only task3 source/evidence audit. No GPU/service/benchmark/installation/server mutation. No model weights or source tree copied to Mac; local outputs contain only audit notes and the file metadata manifest. Root owns publication and any relocation changes.

## Result and workload

Published result should be described as **our best validated task3 C128 aggregate output throughput, 3044.4959568328422 tok/s**. It is not a global leaderboard claim, single-stream decode speed, or the current cache0 C64/120-second workload.

Evidence `results/20261115T150822Z-f37ad671`: 256/256 requests, 128 independent histories with two requests each, peak C128; each prompt131072 =126976cached+4096new, each output1024. Output sum262144 / full drain86.10423653598991s =3044.4959568328422. Wall includes TTFT/queueing/new input/decode/final tail, excludes loading/compile/history preparation. Audit all14checks true. Per-request decode p50=31.325289, TTFT p50=5.827182s/p95=20.510371s, E2E p50=39.697173s/p95=59.059088s. Formal token/accounting audit does not establish model-quality equivalence.

Original launch source is `runtime/patches/balanced_k4_packet_20261115/launch.sh --execute`. Runtime is official nightly vLLM0.34.0rc1.dev302+gbe47189f3, commitbe47189f37f6162991366ff6b91539f6e9d1f432; Python3.12, torch2.14.0, FlashInfer0.7.3, B12X1.5.1, Triton3.8.0, CUTLASSDSL4.8.0, NCCLcu13=2.30.7. Official wheel SHA d0750e03054efef10f10d9e0d5ac1d730b085011587bec2947a5d9507d892c80 (240143526bytes). Saved freeze, readiness and wheel metadata should be published; binaries/venv should not.

Four RTXPRO6000 Blackwell Server Edition96GB, driver580.173.02. TP1/DP4/EP4/PP1, maxseqs32perDP, mbt8576, block256, FP8KV and indexerKV, prefix caching, native hostKVoffload96GiB, B12XMoE, DSparkK4 greedy draft, nativeDBO thresholds256/256, whole-decode graphs to160token, GPUmemoryutil0.88, NCCLSimple16channels. FullTile long-prefill, source FP8packed dispatch, phase/cohort scheduler, workspace/draftcontext/MHC reuse, graphcomm overlap and FC1 register quant epilogue are source composition, not simply flags.

## Dependency closure

`/tmp/c128-sota-files.json` is an exact read-only inventory: 495files,128551537bytes at review, server absolute path/publish relative path/size/SHA/reason. Publish root proposed `c128/`. This is conservative source/test closure, not a proof every optional test is runtime-required. It includes 35small patch directories, source pins/generation manifests, startup `runtime/sitecustomize.py`, benchmark/workload/auditor/preparation scripts, exact corpus, required gate evidence, formal raw records and service command/runtime metadata. Excludes weights, virtual weights, venv, wheels, caches, binaries, pyc, large traces, unrelated serving/credentials and revisions. Do not recursively copy runtime/serving: it contains private token material and is unrelated to this result.

Runtime extension MRO: BalancedK4Packet→BalancedK4→ReuseFusion→PhaseExecution→ExecutionPipeline→RaggedPipeline→StructuralCombo→FullTileStreams→PacketGraph. BalancedK4 binding installs varlen/mixed/ragged replacements before superclass startup; startup sitecustomize loads nightly AgRs config hook, B12XEPv2 ownership/global integration, sourceFP8/async bridge, preloads and sparsezero/alignment. BalancedK4 also installs the FC1 register epilogue factory. A launcher by itself is incomplete.

Runtime-loaded qualifications: `balanced_k4_packet_20261115/gate-evidence.json` (passed limited4rank20cases/rank, transportbytes exact; modelqualityfalse; nativeDBOthread gatefalse); its raw `gpu-gate-20261115/project-gate-summary.json`43.47MB is retained evidence. `results/controllers/materialized-fc1-regquant-full-20261115/summary.json` is read at launch and demands status phase1_GPU_byte_exact_gate_passed/21cases/E64timings. Keep this exact file. `materialized_fc1_regquant_20261115/generation.json` pins original B12Xsource and generated candidate hashes. Source/test directories include all needed gates rather than replacing their evidence with a README.

19core vLLMfiles from balanced_k4 source-pins were compared read-only against installed files AND officialwheel contents: all19hashes match exactly. Thus publication can install that wheel rather than copying installedvLLMcode. Other package hashes remain guarded by included startup/generation manifests; do not remove guards to make a new version boot.

## Exact data

`data/swebench-v1/independent-c128-isl131072.jsonl` is78,972,708bytes (<GitHub100MiB file limit), SHA060bbc509f7a2a6c4a0f8d1b5b2816fcddb9e52f56187315c618a860705c89cf. It can be copied directly server→GitHub by root, without Mac download, to make this workload replayable. Manifest42,473bytes includes128prompt hashes, unique first256token blocks, tokenizerSHA8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf and original encoderSHAaa407637bd2e58f20a16f781ea0bc519d06f74bed49deadaecb5aa5756d7230e.

Generator `prepare_swebench_c128.py` expects704usable real issue/patch records from `/tmp/swebench_all.jsonl`, SHA1a35ed507496ed114acebfdbbe10ae26378565ad00c1080236fc58e4d03da421. That source no longer exists. No exact public download URL/revision was found in task3docs/scripts/configs. Therefore do not invent a HuggingFace recipe or claim arbitrary SWE-bench download recreates exact bytes. Publish final token corpus+manifest for exact replay; regeneration script is provenance only until original source is recovered. Public SWE-bench is upstream dataset family, not an exact pinned replacement for the missing input file.

## Relocation is an implementation requirement, not completed in this audit

Original source uses `/home/zoujiarui/aiinfra/task3` in shell/Python/JSON/pin keys and model at sibling `/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731`. `phase_coord.source.V` pins a nativevenv location; `sitecustomize.py` dynamically imports absolute filenames. B12XFC1integration additionally requires installed source path resolve under task root. Build the dedicated venv INSIDE published c128/runtime/venvs/vllm-nightly-be47189f3, never a shared external env.

Original launcher hardcodes physicalGPU4,5,6,7 and8001. For this session those are user-occupied/prohibited; NEVER run original launcher here. Publication should introduce explicit deployment GPU/port configuration and safe availability check in the detached publish copy, preserving original evidence. Its current hardcoded awkbusy check also assumes4..7, so updating only CUDA_VISIBLE_DEVICES is insufficient. HostKV96GiB needs adequate available CPU RAM.

Blind text replacement breaks manifests: many JSONs pin SHA of rewritten .pyfiles, absolute source keys, generated_source hashes; some source embeds expected digests. Preserve an untouched originalsource manifest and create distinct relocation manifest mapping original→published hashes/paths. Update only deployment code+live validation pins, retain original formal measurement evidence unchanged, then run import/CPU/dryrun smoke checks. No fresh GPU portability verification is established by this audit. Do not claim plug-and-play until relocation setup actually exists and passes those checks.

Benchmark is stdlib-only; original formal invocation requires `--dp-size4 --branch-offset1200 --decode-warmup-tokens32 --reference-manifest .../workload-manifest.json`. The original reference was results/20261113T224326Z-2acda2de/workload-manifest.json. The resulting new run records actual cache counts independently.

Strict auditor currently compares whole manifest AND measurement_source_sha256. Relocated corpus_path/contract path changes create differing pathfields and contractSHA despite identical prompts. Keep original audit result as historical evidence; a new deployment needs either its own local reference measured with unchanged local contract OR a separately reviewed portability audit that checks exact corpus/prompt hashes/token/timing while explicitly recording path-only differences. Do not silently weaken the historical auditor or relabel a failing strict audit as passed.

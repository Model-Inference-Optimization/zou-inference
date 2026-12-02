# Root-owned qualification (not executed)

Use physical0–3 only, after exact owned idle service stop. Never use old gate
launchers hardcodedGPU4–7. Build the new gate inside this experiment, retain all
sources and raw failures. No shared dependency/model/package edits.

Initial source template: scripts/packet_grid_gpu_gate.py (full two-lane real
packet chain, different int32/int64 and changed-input graphs). Adapt to a new gate
with A native packet and B c64_m16_split.packet_impl.run_prequant. Install the
selected parent/adapter fixtures as the template does; call integration.install()
with SYN_C64_M16_SPLIT=1 after parent setup and before allocating/warming candidate
bindings. Root must inspect generated frontend and external phase compiler witness.

Minimum native geometry: E64/H4096/I2048/topk6, plannedglobalrows256/320; both route
ID widths, realstrided packet ABI and nonidentityEPmap. Native scratch nbytes must
cover fullintermediate via the existing plan. Before candidate replay inspect
compiled backend c64_m16_plain_split=True, external_materialized_fc1/2=True,
sourceM16 in both phases, actual token-major producer and gather. Check entire
FC1 intermediate payload/scale bytes against matched full-intermediate FC1 oracle,
not merely final allclose. Prove real full-K FC2 called (not fallback).

Routepatterns: uniform, skew/hotexpert, noowned, oneowned, multitileexperts;
validrows0/1/7/15/16; signed/zero weights; poison inactive IDs and weights; source
weights/scales/payload immutable; guards and unowned output untouched. All-zero
analytic output exact. Baseline self-repeat and candidate self-repeat recorded.
Final output compare against independent dequant FP32 oracle, matching native
fullK phase2 oracle and originalpartialslice chain. Project relativeL2<=.03,
cos>=.999 is a floor, not full-model accuracy. Full-K accumulation changes rounding.

Graph capture with changed input/weightscale/route/gains across generations,
NaN output poison and0xA5/0x5Ascratch poison; two-private-stream overlap and joined
completions. ABBA end-to-end packetproducer+MoE+combine timing, maxrank latency,
compile/cache excluded. No isolated phase timing promoted as service gain.

Only after those gates, root may create a fresh model candidate with extension
c64_m16_split.extension.M16SplitWorkerExtension andenvSYN_C64_M16_SPLIT=1, retaining
selectedK4config. Existing parent warmup runs realselected rows beforegraphcapture.
Require fourstartupmarkers and nofallbackfor256/320. RPC:
POSTownedlocalhost18011/collective_rpc with
{"method":"task3_execution_pipeline_status","args":[],"kwargs":{},"timeout":60}
Lookm16_split.installation andcounters. HTTPDP4RPC currentlyreturnsrank0only;
requireotherworkeractivationfromlogs/compilerrecords.

Model quality: teacherforced logits/statistical quality on actual model, identical
prompt+seed baseline self/candidate comparisons, mixed/decode transitions. Token
lengths/smoke/acceptancerate alone insufficient. Then unchangedofficialsynthetic-v1
C64(4100input1024output/cache0) andraw accounting. No5000/speedup claimbeforetest.

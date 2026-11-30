# FP8 plus nightly async: explicit bridge candidate

The current synchronous FP8 hook alone DOES NOT enable FP8 in the nightly async path. The async overlay directly quantizes through `_quantize_and_setup_dispatch(..., defer=True)` in eager, which leaves BF16. During capture it calls `_ORIGINAL_PREPARE` saved when the overlay was installed; installation requires the original native method, so that reference predates FP8 entry. ModularKernel calls prepare_async whenever supports_async is true, bypassing the patched synchronous prepare.

`fp8_async_bridge.py` is an independent candidate. It is not automatically installed and has not modified the running full-model worker. In a NEW worker, install the nightly async overlay, EP v2/ownership/global-map integration and FP8 entry first. Then set `TASK3_AGRS_FP8_ASYNC_BRIDGE=1` and call `fp8_async_bridge.install(exact_overlay_module)`; omitting the argument resolves the actual installed prepare_async module. This bridge resolves FP8 entry through the installed synchronous function.__module__, preserving root’s `task3_agrs_fp8_entry` module instance and its gate registry. Importing a second generic entry module would lose that registry and is avoided.

Only prepare_async is replaced. Known dynamic shapes quantize source-local rows on the calling compute stream, then use the existing `_enqueue` machinery to move only uint8 payload+UE8M0 extras/weights/IDs to the existing comm stream. Its event-order/record_stream/DBO handoff and receipt callbacks are reused. Every invocation closes over its own q/scale/receipt and keepalive tuple; there is no shared global quant buffer or current receipt.

The existing finalize_async and combine allocator are unchanged. Their WorkspaceManager partition by ubatch/execution lane and separate eager/graph storage domains remain in force. Capture uses the installed synchronous FP8 prepare with no eager receipt events. Unknown/micro rows delegate to the original asynchronous BF16 path BEFORE quantization, and its original capture behavior remains native BF16.

CPU evidence: `async-bridge-cpu-contract.json`. `verify_async_bridge_cpu.py` executes the actual factory-generated function with fake operation boundaries, verifies source-quant before dispatch, separate lane keepalives/receipts, reverse receive order, exactly one completion wait per lane, capture without an eager receipt, tiny fallback before quant, nondeferred fallback, and LoRA rejection. It imports no torch and initializes no CUDA.

This is CPU-only qualification. Before enabling a dynamic+FP8 combination, run a separate actual four-rank async/DBO/execution-lane/changed-route Graph gate, then full-model numerical and formal workload gates. The passed synchronous four-rank FP8 test does not qualify the bridge, and stacking flags does not prove combined activation.


## Real asynchronous four-rank gate (GPU passed)

The new `probe_distributed_async_fp8.py` directly invokes installed
`prepare_async`, its callbacks/receivers, real `PrequantExperts.apply`, and
unchanged nightly `finalize_async`/BF16 reduce-scatter. Its BF16 baseline uses
the same incumbent fused-map frontend, avoiding attribution of remap removal
to FP8.

The gate covers two explicit workspace lanes with reverse receive order,
repeated staging reuse, exact collective operands and source-local quant rows,
uneven/zero local sizes, tiny BF16 fallback, changed-input/route CUDA Graph
replays, and eager/graph storage-domain isolation. Two native `UBatchContext`
threads also run the installed `FusedMoEKernelModularImpl._prepare/_finalize`
callbacks for 3 and 4 layers, including the absent-peer tail, with real experts.

No dynamic variable-lane ActiveRing claim follows from this two-ubatch gate.
No full-model throughput claim follows from synthetic canary timings.
Use `run_distributed_async_fp8.sh NEW_RESULT_PATH` only after the coordinator
hands over idle GPUs 4-7; the launcher independently checks GPUs, active
services/benchmarks, a new result directory and port 29866.


### Actual GPU result

`results/task3fp8-async-distributed-attempt1/summary.json` records the first
attempt passing on physical GPUs 4, 5, 6 and 7. The concise gate is
`results/async-distributed-gate-summary.json`. All four ranks passed all five
size cases: [32,32,32,32], [128,128,128,128], [3,17,65,0], [0,3,17,65],
[1,0,3,0]. The 280 recorded cross-path numerical checks were finite;
max relative L2 was 0.0102595994 and min cosine was 0.9999473095.
Actual transport observations confirmed local source quantization, uint8
payload plus uint8 K32 scales, unchanged BF16 RS, and BF16 micro fallback.

The qualified bridge SHA256 is
`f5f440f21fa6a62f0fb0585942b7ff18120bc9e632718b1b95650b544f3a5c5b`;
nightly overlay SHA256 is
`d3a2112ba91a99fe026fe83ccd1d8988c714043a12bf73d6bad5c969fa333e70`.
The bridge's static metadata remains conservative and says CPU-only/pending;
the external pinned result above is the authoritative subsequent GPU evidence.
No bridge source was changed after qualification.

GPU processes exited normally and nvidia-smi confirmed 0 MiB/0% and no compute
PIDs on all four cards before returning the allocation to the coordinator.

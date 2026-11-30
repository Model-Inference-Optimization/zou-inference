# Capture-local AgRs overlap candidate

Everything in this directory stays under server task3. No installed package is
modified, and no service is started by importing these files.

## Observed source bottleneck

- agrs_async_nightly: capture prepare/finalize invoke synchronous originals and
  return hook=None.
- agrs_fp8_research/fp8_async_bridge.py: a second capture branch also returns
  hook=None.
- ModularKernel triggers DBO handoff only when the hook is non-null.
- PyNCCL AG/RS enqueue on the selected current stream. UBatchRunner supplies a
  shared capture compute stream and a communication stream.

## Candidate

Install graph_overlap.install() LAST after the nightly adapter and, when used,
the FP8 entry plus its async bridge. Require TASK3_AGRS_GRAPH_OVERLAP=1.
This is an explicit new-worker candidate, not integrated into the active launcher.

During capture, record new compute-ready and comm-done events for each AG/RS.
Communication waits on ready. Preserve a non-blocking handoff hook. Only the
owning receiver waits on done. Keep graph storage separate from eager storage,
and never attach these events to persistent CombineStorage.last_done.

The existing eager implementation stays unchanged. FP8 uses the exact installed
plan gate; unsupported shapes use the BF16 graph path before any FP8 quantization.

## Validation remaining

CPU contract verifies dependency ordering, peer-hook nonblocking behavior, tail
peer handling, FP8 fallback, and event lifetime. It does not qualify CUDA behavior.

Before service use, run on four allowed GPUs: all ranks in identical collective
order, changing payload/router inputs over many graph replays, FP8 and BF16
gates, uneven/tail lane cases, layer-to-layer storage reuse, and graph/eager/graph
transitions. Compare results with the synchronous reference. Capture must rejoin
every comm branch before completion. A trace must show separate comm/compute
streams and overlap. Only a full valid C128 workload gives a performance result.

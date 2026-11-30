# External-ID-correlated FP8 trace attribution

`analyze_correlated_trace.py` is CPU-only and imports no torch. Existing raw Chrome JSON or JSON.gz traces can be supplied as baseline/candidate. It never starts profiling, a GPU process, a service or a request.

Ownership joins, in order:

1. GPU External id -> CPU op External id -> same-thread nested CPU ancestors.
2. GPU CUDA correlation -> runtime/driver launch -> launch External id -> CPU ancestors.
3. CUDA correlation -> exact host launch nested in a CPU interval on that host thread (reported as a distinct fallback).
4. Within ONE trace only: propagate a previously semantically anchored exact device/context/graph/node key, unless its anchors conflict. IDs are never joined across traces or processes.

`task3_agrs_fp8::source_quant` identifies source quantization. Exact B12X custom-op anchors identify the dynamic launch, including its internal prologue work. MoE AG/RS require a proven `moe_forward` CPU ancestor; kernel operation text is used only to refine AllGather/ReduceScatter after ownership is established. A source-quant descendant in that exact MoE call establishes FP8 AG. `bf16` in the already-owned RS operation identifies BF16 RS. No kernel name alone establishes source quant, MoE or AgRs ownership.

Opaque graph replay is left as `opaque_graph`. Name-only hypotheses are listed separately, explicitly not attributed totals. A trace containing only cudaGraphLaunch and execute_context annotations cannot recover lost per-node CPU semantics. Collectives implemented as generic SendRecv may retain only `moe_other_collective`; additional phase markers in a future authorized trace are needed for stronger AG/RS discrimination. Do not infer them solely by appearance or chronological GPU proximity.

## Completed CPU baseline reads

- `results/correlated-baseline-cold-rank0.json`: existing cold-history rank0, 344 exact B12X and 344 MoE CPU anchors. Strict relevant-stage sums: AG 2,191,301.787 us, B12X launch 1,719,024.040 us, BF16 RS 2,492,931.469 us. Other model work intentionally remains outside this targeted classifier.
- `results/correlated-baseline-mixed-rank0.json`: existing mixed rank0, again 344 exact B12X/MoE anchors; AG 2,273,333.069 us, B12X 1,714,083.395 us, BF16 RS 2,482,323.629 us, plus explicitly opaque graph segments.
- `results/correlated-baseline-decode-rank0.json`: existing steady decode rank0 has no exact MoE/custom-op CPU anchors. Strict stage attribution is zero; 539,914.120 us is marked opaque graph, not silently assigned using kernel strings.

These are diagnostic sums over differing trace windows, not directly comparable phase performance scores. Exact source hashes and evidence examples are embedded in every report.

## CPU self-test

```
python3 runtime/patches/agrs_fp8_research/analyze_correlated_trace.py --self-test
```

Tests cover direct external-ID joins, runtime correlation, CPU ancestry, misleading kernel names, opaque graphs, same-trace graph-node propagation and conflict rejection. Evidence: `trace-analyzer-cpu-contract.json`.

## Analyze a new raw trace against the matching baseline

Use a new output filename. Supply corresponding phases and workload windows; the script does not repair mismatched measurement contracts.

```
python3 runtime/patches/agrs_fp8_research/analyze_correlated_trace.py \
  --baseline /absolute/path/to/matching-baseline.pt.trace.json.gz \
  --candidate /absolute/path/to/new-fp8.pt.trace.json.gz \
  --phase cold_history_prefill \
  --output runtime/patches/agrs_fp8_research/results/NEW-comparison.json \
  --emit-kernels runtime/patches/agrs_fp8_research/results/NEW-kernel-evidence.jsonl
```

Keep candidate transport inference on its default `auto`: an FP8-enabled service still has genuine BF16 micro/unknown-shape fallbacks. A globally enabled flag is not proof that every AG used uint8. Optional declared transport flags are explicit user assertions, not trace-derived evidence.

The detailed evidence includes kernel and runtime correlation IDs, GPU/CPU External ids, exact CPU ancestry, semantic reason, graph identity, stage, duration and stream. Reports include sums, medians, p95, interval unions and per-CPU-invocation normalization. There is no automatic speedup claim, physical PCIe-byte inference, target/draft guess or reconstruction of a global critical path.

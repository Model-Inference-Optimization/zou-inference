# Preserve compressed AgRs for B12x (inactive candidate)

Recommended next seam: MXFP8 gather plus local BF16 reconstruction, conditional on a rank-consistent global token count. Implemented in `b12x_ep_mxfp8_gather.py`, not activated.

## Existing interfaces

1. `FusedMoEKernelModularImpl._prepare` passes the expert's `expects_unquantized_inputs` property into NaiveDPEP as `defer_input_quant`.
2. NaiveDPEP `_quantize_and_setup_dispatch` already supports `quant_dtype="mxfp8"` and forces non-swizzled scales.
3. Actual tensors sent are FP8 E4M3 `[M,4096]` and uint8 E8M0 `[M,128]`; AgRs gathers scales in `extra_tensors`.
4. `_unwrap_scale_and_prepare_for_moe` only swizzles NVFP4, so MXFP8 stays row-major.
5. The proposed subclass dequantizes into the tail of caller-owned workspace2 using one Triton kernel. The base EP adapter still performs routing and B12x computation.
6. BF16 output combine/reduce-scatter stays untouched. Async AgRs's existing original-prepare callback therefore naturally includes the quantized gather.

## Safe per-shape policy

The subclass consults `get_forward_context().dp_metadata.get_chunk_sizes_across_dp_rank()`, the exact source used by `AgRsAll2AllManager._get_sizes`. At sum(sizes) >= 32 it requests quantization; below it, or without metadata during startup, it keeps BF16 input. The threshold is configurable with `TASK3_B12X_MXFP8_MIN_GLOBAL_TOKENS`.

Never decide communication dtype from each rank's local M: uneven rank sizes would mismatch collective dtypes. Global shape is shared. Graph replay and DBO chunk-size consistency still require a distributed canary.

This small-M exception matters: native B12x's W4A8 tiny_decode band actually uses BF16 inputs without initial MXFP8 quantization. Blindly compressing every M would add a new quantization step to that path.

## Bytes and costs

For H4096:
- BF16 gather input: 8192 bytes/token.
- MXFP8 gather input plus scales: 4096 + 128 = 4224 bytes/token.
- Input-gather payload reduction: 48.4375%.
- Since BF16 reduce-scatter is unchanged, aggregate gather+combine payload reduction is about 24.21875% before route metadata/collective protocol overhead.
- At 192 local verify tokens/rank and 4 ranks, incoming remote payload saved is 3*192*(8192-4224) = 2,285,568 bytes/rank/layer; 43 layers is approximately 98.28 MB per verification step.
- Dequantization reads 3,244,032 bytes and writes 6,291,456 bytes at global M768, i.e. about 9.54 MB of local traffic and one kernel per layer. Plus one pre-gather quantizer and one extra scale gather. These are costs to measure, not free speedup.
- MXFP8 E4M3 values times E8M0 powers of two are normally exactly representable in BF16. CPU tests on 262,144 values, including zero/tiny/large scales, found native B12x reference vs vLLM reference and quant-dequant-requant all identical. This does not prove the GPU kernels or whole model yet.

## Qualification

`probe_mxfp8_transport.py --run-gpu` requires exactly one free authorized visible GPU. It checks actual FlashInfer/vLLM MXFP8 quantization against B12x reference, exact Triton dequantization, poisoned output, graph replay, and changed source data. This file has NOT been GPU-run.

After transport probe: actual model canary should cover M on both sides of 32, uneven DP request counts, zero-local experts, short KV, DSpark and graph replay. Only then compare B12x BF16-gather versus B12x conditional-MXFP8-gather, retaining the same formal workload and all other settings. Cross with AgRs async and speculative depth rather than discarding either technique from an isolated loss.

Optional activation requires BOTH `TASK3_ENABLE_B12X_EP_RESEARCH=1` and `TASK3_ENABLE_B12X_MXFP8_GATHER=1`, plus explicit `install()`. Importing this module does not activate it.

## Why not hand prequantized input to B12x directly?

The current public `fused_moe.bind` binds `a` with the prepared BF16 I/O dtype. `b12x_moe_fp4` checks prepared_dtype == a.dtype. The dynamic launch's fake input pointer is hardcoded BF16; its route producer reads BF16 and quantizes blocks internally. The packed-A scratch fields are internal outputs of routing/quantization, not an external-input contract.

A direct MXFP8-input optimization requires a real kernel ABI addition: FP8 values + E8M0 row-scale pointers; route producer must copy/re-layout those payloads instead of loading BF16 and recomputing amax; preserve FC2 requantization; support both shared-input/materialized and route-expanded modes. That is more work than a Python binding switch.

## Why not switch DeepGEMM/B12x by M first?

DeepGEMM expects logical packed MXFP4 weights with its packed E8M0 scale format; B12x reorders both weights and scales in-place to QMMA layout. Two simultaneously usable backends need distinct prepared owners.

For E64/H4096/I2048, each extra weight copy is 768 MiB/layer plus 48 MiB scales. Across 43 routed layers this is about 34.27 GiB/GPU (excluding draft extra). That would reduce the KV budget substantially on a 96GB card, directly affecting the long-context workload. A wrapper also needs different input/FC2 quantization recipes: DeepGEMM uses FP8 K128, B12x MXFP8 K32. Prefer the compressed-gather adapter first; use per-M dual-backend dispatch only if measured kernel gains justify extra residency or a common weight layout is implemented.

# Standalone deterministic cutoff repair V2

CPU-ready GPU primitive candidate, **not installed in any model/service**. Native prefill selector still executes once into its contiguous rows×512 output. For each row a bounded Triton CTA gathers original selected scores to determine the exact cutoff. All strict-above candidates are retained; if the cutoff is ambiguous, lowest logical IDs at that exact score fill the remaining slots. Output is always ascending logical IDs and -1 padding last. No approximate epsilon comparison, threshold change or floating score perturbation.

Inputs FP32 logits width1..65536 with original row starts/ends and strides. Native IDs are LOCAL to that range: validate 0<=id<hi-lo, gather score at lo+id, output col-lo. Score -inf INSIDE the extent is a valid sortable score; +inf is also selectable; only positions OUTSIDE the extent are invalid. NaN in the valid extent is a hard diagnostic failure status. Invalid starts/ends and invalid native cutoff/count are also failure statuses. Caller must check the fixed rows×4 int32 status workspace before trusting output. Status fields: error0/geometry1/NaN2/native-cutoff3; ambiguous flag; strict-above count; slots required from cutoff ties. A nonzero error never becomes a quality pass.

No tensor allocation, host sync or unordered atomic inside the primitive; caller preallocates output/status. One CTA loads/reduces the complete bounded row. Ambiguous tie/short rows use prefix scans and disjoint compact stores; no cross-CTA ambiguity. No ambiguous ties uses the original selected set plus ascending sort. Full-row scan still has overhead even on the unambiguous path; this first candidate prioritizes explicit semantics, and must be timed before performance integration. Width65536 resource/compile feasibility remains to be tested on actual SM120.

Original native output is contiguous512; input-logit arbitrary valid strides retained. Full valid-row tails0..512 return all positions inside the range, including -inf scores, plus -1 padding. The GPU gate FIRST records actual native all-inf range behavior at nonzero start7 for extents0/1/511/512/513/1024, requiring local IDs, exact valid count and padding. A mismatch preserves raw evidence and stops instead of assuming the native contract. Duplicate or invalid native selector behavior is checked against an independent stable argsort oracle by the standalone gate. Full score ties choose smaller column/logical IDs, then canonical order. This may change an arbitrary native selected set at equal cutoff; it is only a deterministic valid top-k rule, not evidence that full model64K drift is caused by ties.

`gate.py` defaults no action/no CUDA import. Root schedules physicalGPU0 in isolation, model/HTTP/service/process actions absent:

```sh
CUDA_VISIBLE_DEVICES=0 WORLD_SIZE=1 TASK4_RUNTIME=0 PYTHONDONTWRITEBYTECODE=1 \
 /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -B \
 /NEW/V2/PACKAGE/gate.py --run-gpu \
 --results /home/zoujiarui/aiinfra/task4/results/stable-cutoff-v2-UNIQUE
```

GPU gate pins actual stable-libtorch binary/customops/importer source, verifies actual imported module and CUDA dispatch, tests random widths513/1024/16384/65536, exact score ties500+500, zeros,+inf, nonzero starts, every valid tail0..512, fixed guarded output/status, unchanged input/same pointer, repeated calls, explicit NaN/geometry failure status, and two private streams in eager and captured graph modes with changed input phases. Stable `torch.argsort(descending=True,stable=True)` supplies the independent exact tie-break oracle. Buffers never overlap; all raw failure tensors and partial summary retained.

Nine CPU semantic tests passed, including all513tail lengths, randomized/nonzero extents,500+500ambiguous ties,zero/+inf,NaNpolicy,invalidcutoff and noallocation/atomic/source constraints. No Torch/vLLM/CUDA/GPU/HTTP/server/process action was run in preparation. Native/GPU correctness, graph safety, performance and full-model numerical quality remain unqualified. Original3%/.999 requirements unchanged.

V1 remains unchanged with its actual random513 failure. That failure was caused by interpreting original request-local IDs as absolute columns when rowStarts!=0; V2 fixes kernel gather/store coordinates, CPU oracle and GPU stable argsort oracle consistently. The archive reference selector supports this local-ID convention, but its exact revision is not asserted identical to current loaded binary: actual native mask/local contract is checked at runtime before qualification.

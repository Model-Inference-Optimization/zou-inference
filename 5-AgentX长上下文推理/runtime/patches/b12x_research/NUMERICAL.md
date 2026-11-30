# Synthetic numerical qualification, 2026-11-12

The parent-run decomposition supports proceeding to a controlled official-model
canary with the BF16-gather EP adapter. It does not establish bitwise equivalence,
end-to-end model quality, distributed correctness, or Task3 throughput.

Evidence: `task3/results/b12x-ep-gpu-partials-20261112-a.log` on one authorized
SM120 GPU, using synthetic native MXFP4 weights with the official geometry:
H4096, I2048, E256, top-k6, four E64 partitions. All arms use identical source
weights; preparation clones both weights and scales because B12x repacks them
in place. No checkpoint was converted or changed.

## Measured decomposition

Values below are relative L2 error in **percent**, not fractions. The diagnostic
uses one repeat per shape, so these are observed comparisons, not distributions
or statistical upper bounds.

| Gathered M | Full E256 repeat | EP sum versus full | Masked-global sum versus full | E64 partial versus masked E256 |
|---:|---:|---:|---:|---:|
| 1 | 0.8553% | 0.8810% | 0.9030% | 0–0.7600% |
| 32 | 1.1861% | 1.2984% | 1.3045% | 0.8872–0.9521% |
| 192 | 1.1446% | 1.2257% | 1.3064% | 0.7833–0.8348% |
| 768 | 0.1488% | 0.3658% | 0.3660% | 0.0851–0.0945% |

"Masked-global" keeps the full E256 prepared weights and global IDs, but masks
routes owned by the other three ranks. It therefore isolates the effect of
splitting the same weighted sum without remapping expert indices or weights.
Partial sums in this synthetic probe accumulate in FP32 then cast to BF16; this
does not reproduce the exact BF16 collective summation tree used by a real
four-GPU reduce-scatter.

All GPU route-ID and route-weight assertions against an independent ownership
mask passed exactly. Ownership counts total M × 6 at every shape. CUDA graph
replay after changing route data passed; every all-nonlocal result was exactly
zero even after poisoning reusable output/scratch.

For M768, all six tests with a single active route per token were **bitwise
equal** between E256 and the sum of E64 partitions. This is strong evidence that
the mapping and prepared weight indexing are correct at the target verification
shape. Single-route comparisons at M1/32/192 were not bitwise equal: their
relative L2 ranges were 0.4551–0.4898%, 0.6687–0.6796%, and 0.5759–0.5799%.

## Interpretation and limits

B12x's nondeterministic BF16 atomic accumulation and execution partitioning
explain the main observed discrepancy more plausibly than routing loss or
renormalization. At M768, the EP comparison is essentially the same as the
masked-global decomposition. At smaller M, the native full E256 repeat is
already variable by about 0.85–1.19% in relative L2.

This is not solely the final top-k reduction: `tiny_decode.py` splits FC2 work
across intermediate K groups and uses `scatter_add_bf16x2`. The dynamic path
also uses atomic output accumulation. Consequently, even a single selected
expert can have reduction-order differences. E256 and E64 plans may also choose
different tiling. The experiment does not prove that every difference is
stochastic, and it should not be summarized as a bitwise-equivalence result.

The coarse probe gate (relative L2 ≤ 3%, cosine ≥ 0.999, finite output) is a
sanity filter for synthetic computation. It is not a model-accuracy criterion.
Official-model generation, speculative verification/acceptance behavior, long
KV state, and actual DP4 collectives remain separate requirements.

## Recommended next gate

1. Start with the base BF16-gather adapter and the unchanged official checkpoint.
2. Check coherent output and a fixed, comparable canary set; include short KV,
   cache-boundary cases, changed request batches, and graph replay.
3. Verify real TP1/DP4/EP4 gather and reduce-scatter, including uneven local
   token counts and ranks with no local expert contribution.
4. Inspect speculative acceptance/output lengths before a warm-cache C128
   screening run, then use the full 256-request wall-time metric for any score.
5. Qualify optional MXFP8 gather independently before combining it with the base
   adapter. It was not included in this numerical run.

Interpret performance jointly with speculative depth, graph sizes, batch-token
budget, and DBO settings. A loss in one combination does not rule out a useful
interaction in another.

# Inactive constant-N Qnorm launch candidate

CPU cache inspection found300 Qnorm specializations,294 with the same cubin SHA and6 with another. The kernel's constexpr N is unused in the body. This independent copy changes only the passed constexpr N from q.shape[0] to0 while retaining runtime grid(q.shape[0],64), pointer ABI, math and all fallback guards. AST gate proves all other code identical and N unused.

Current live Qnorm implementation and cache stay unchanged. This package is not GPU/model qualified and is not automatically installed. Future GPU gate must reuse source shape matrix, changed-input graph fallback and full worker smoke, then measure dynamic mixed shapes; cache duplication alone does not prove a leak or predict whole-model speed. Underlying kernel constants remain inherited and source-pinned.

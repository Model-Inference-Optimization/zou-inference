# Inactive context-weighted placement candidate

Current token-work routing charges equal residual prefill tokens equally regardless of history length. This candidate preserves upstream request, prefix hashing/cache salt, explicit rank, cancellation, completion, per-generation telemetry and cache-feedback handling. It adds query/key context exposure to the placement score only; scheduler behavior is unchanged.

Residual work prior: `r * (1 + (L - r/2) / 65536)`, where L is prompt tokens and r is remaining query tokens. This is an analytic prior, not a measured latency model. Orphan work keeps the original token charge because current telemetry lacks its prompt length. Pending requests preserve initial prompt length in a private metadata map and remove it only after completion.

Evidence: actual GPU indexer wrapper gate M512/N65536 median .85615468ms vs same M512/N131072 1.65527463ms. Historical AgentX trace shows rank compute imbalance, but belongs to an older reference service, so cannot establish this candidate's gain. Current candidate012 request events include CPU external cache restores, so a local-cache miss must not be counted as complete recomputation.

Not active. Fresh bootstrap must call this package's install instead of original install, while retaining original scheduler. Never stack after the original route hook. Existing service sources must stay frozen through its full suite. CPU fixture tests do not establish GPU correctness, output quality or end-to-end improvement.

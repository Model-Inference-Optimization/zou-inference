# Native noDBO scheduled-budget control

This independent derivation retains the four-DP EngineCore/Worker idle transaction
from scheduler_policy_research while exposing only max_num_scheduled_tokens.
It fixes DP4/EP4/TP1/PP1, enable_dbo=false and one allocated ubatch. It never
changes max_num_batched_tokens, max_num_seqs, DBO thresholds, graph collections,
weights or KV capacity.

runtime/sitecustomize.py now installs this import hook as its first optional
branch only when TASK3_SCHEDULER_BUDGET_NODBO=1. No new startup layer is needed.
The previous sitecustomize source is backed up in
baseline_observability_research/sitecustomize-before-nodbo-budget-20261113T163841Z.py.
The change affects future Python processes, not already imported workers.

For a fresh service managing all four DP engines, keep one API frontend
(--api-server-count 1) and enable the existing dev-mode loopback control API.
After the harness stops producing requests:

1. Pause with mode=wait, clear_cache=false, and wait for full idle consensus.
2. Invoke existing collective_rpc method task3_scheduler_budget_nodbo, args
   containing one JSON string such as {"max_num_scheduled_tokens":4096}.
3. Require committed_while_paused and all four unique EngineCore/Worker ACKs.
4. Resume the same service and begin the next diagnostic measurement.

Only budgets in (0, startup scheduled/allocated capacity] are admitted. Default
baseline capacity8192 can therefore screen2048/4096/6144/8192 without reloading
weights or recreating KV. Failure retains the pause and exact rollback evidence;
an uncertain transaction requires restart. No control collective enters model
steps. CUDA graph dispatch already chooses from the existing immutable catalogue;
changing the scheduler's CPU token admission does not change captured kernels.

The eight CPU tests pass for repeated/shared/separate configs, immutable capacity
and DBO fields, invalid/overflow values, idle consensus, failed or forged ACKs,
exact None rollback, unchanged graph catalogue and native unrelated RPCs.
No GPU or running service has been exercised by this directory. Do not run the
old three-field DBO search_controller against this one-field endpoint.

Preserving KV also preserves newly processed suffixes: repeated identical formal
prompts would cache the4K new input. Use disjoint suffixes for diagnostic screening
and preserve the primary workload contract for final accepted measurements.

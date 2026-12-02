CPU-prepared GPU4–7 quality controller. Preparation sends no HTTP or GPU requests.

Run only after root has completed and reviewed the fresh service launch:

python3 -B /home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu4567-20261202/quality/run_quality.py --run --service-dir /home/zoujiarui/aiinfra/task4/results/agentx-c64-native4567-20261202-01

Default without --run prints a request-free plan. All actual requests are serial stage cohorts at http://127.0.0.1:18131. The controller never starts or signals a process. It checks only physical GPUs 4–7 via the original read-only identity queries, validates fresh PID/start ticks/argv/named environment, worker ancestry and UUID map, launch manifest and bootstrap/source hashes. A previous validation_started state rejects before begin_validation; sticky failures are never reset.

Fresh run evidence includes target8 (128/4097/65536/prose257, two repeats) against stable1400 full129280 logits at original relative L2≤.03 / cosine≥.999, mixed output128×8 repeat and exact stable1715 outputs, balanced 65536×4×2 output128 repeat and exact stable1715 outputs, actual all4/two-lane MoE/expert/cap deltas, original SharedFS16 replay with complete crossrank32 token identity, allrank tiled sticky status/callback growth. Historical receipt and oracle hashes must remain unchanged.

This controller does not claim full-model quality, long1024 qualification, or balanced full-logit split/unsplit cross-reference. Balanced activation is separate from the selected mixed logit evidence. Original failures are not edited or relabeled. Controller completion is quality-LABEL/complete.json; failures are retained in quality-LABEL/failure.json. A fresh run is required if validation has already begun.

Original immutable dependencies remain under old W. Runtime source is not patched by this controller. The only target adaptations are live snapshot binding, endpoint, worker identity and a pure token_hash import substitution; output retains the exact original request body with the previously audited one-callsite ThreadPoolExecutor repair. SharedFS uses unchanged original Replay.run with new live identity and endpoint.

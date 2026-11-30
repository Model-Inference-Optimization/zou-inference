#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export TZ=Asia/Shanghai

seed="${1:-42}"
out="${2:-results/dspark-k2-b12x-batch-sharded/c64-seed42}"
health=http://127.0.0.1:18007/health
nvidia-smi -i 4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits |
    awk '{if ($1 > 32) used++; count++} END {exit !(count == 4 && used == 0)}'
if curl -fsS --max-time 3 "$health" >/dev/null 2>&1; then
    exit 1
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
exec >"$out/driver.log" 2>&1

echo "$(date -Is) starting DSpark K2 + b12x with batch-sharded sampling"
bash scripts/start-baseline.sh --moe-backend b12x --enable-batch-sharded-sampling \
    --speculative-config '{"method":"dspark","num_speculative_tokens":2}' \
    >"$out/service.log" 2>&1 </dev/null &
model=$!
cleanup() {
    kill -TERM "$model" 2>/dev/null || true
    wait "$model" || true
}
trap cleanup EXIT
trap 'exit 143' TERM

echo "$model" >"$out/service.pid"
ready=0
for _ in $(seq 1 180); do
    if ! kill -0 "$model" 2>/dev/null; then
        echo "$(date -Is) model exited during startup"
        exit 1
    fi
    if curl -fsS --max-time 3 "$health" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 5
done
test "$ready" = 1
grep -F 'Using B12X_MXFP4_MXFP8 Mxfp4 MoE backend' "$out/service.log"
echo "$(date -Is) Synthetic and Prose C64 seed $seed"
curl -fsS --max-time 10 http://127.0.0.1:18007/metrics >"$out/metrics-before.txt"
rc=0
python3 -u scripts/bench_remote.py --profiles synthetic-v1,prose-v1 --concurrency 64 \
    --seed "$seed" --out "$out" >"$out/run.log" 2>&1 || rc=$?
curl -fsS --max-time 10 http://127.0.0.1:18007/metrics >"$out/metrics-after.txt" || true
echo "$(date -Is) benchmark exit $rc"
exit "$rc"

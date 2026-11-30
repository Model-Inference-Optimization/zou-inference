#!/usr/bin/env bash
set -euo pipefail
# Public Prose entry; never stop another process or read private key files.
mode="${1:---dry-run}"
[[ $# -le 1 && ( "$mode" == --dry-run || "$mode" == --execute ) ]] || { echo 'Usage: serve.sh [--dry-run|--execute]' >&2; exit 2; }
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PROSE_PYTHON:?Set PROSE_PYTHON to your dedicated venv/bin/python}"
model="${MODEL_DIR:?Set MODEL_DIR to official DeepSeek-V4-Flash-0731 directory}"
gpus="${GPU_IDS:?Set exactly physical GPU IDs 0,1,2,3}"
port="${PORT:-18007}"
[[ "$gpus" =~ ^[0-3],[0-3],[0-3],[0-3]$ ]] || { echo 'This assignment permits only physical GPU IDs 0,1,2,3' >&2; exit 2; }
IFS=, read -r g0 g1 g2 g3 <<<"$gpus"
[[ "$g0" != "$g1" && "$g0" != "$g2" && "$g0" != "$g3" && "$g1" != "$g2" && "$g1" != "$g3" && "$g2" != "$g3" ]] || { echo 'Duplicate physical GPU IDs rejected' >&2; exit 2; }
[[ "$port" =~ ^[0-9]+$ && ${#port} -le 5 ]] && ((10#$port>=1024 && 10#$port<=65535)) || { echo 'Port must be 1024..65535' >&2; exit 2; }
port=$((10#$port))
cmd=("$python" "$(dirname "$python")/vllm" serve "$model"
  --tensor-parallel-size 4 --host 127.0.0.1 --port "$port"
  --served-model-name deepseek-v4-flash --moe-backend b12x
  --enable-batch-sharded-sampling
  --speculative-config '{"method":"dspark","num_speculative_tokens":2}'
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"results/profiles","ignore_frontend":true,"torch_profiler_use_gzip":true,"torch_profiler_with_stack":false,"capture_torch_profiler":false,"max_iterations":8}')
if [[ "$mode" == --dry-run ]]; then
  printf 'CUDA_VISIBLE_DEVICES=%q ' "$gpus"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi
"$python" -I "$root/tools/prepare_runtime.py" --root "$root"
# Selected physical GPUs only. Refuse existing processes/memory; never kill jobs.
busy=$(nvidia-smi -i "$gpus" --query-gpu=memory.used --format=csv,noheader,nounits)
if ! awk '{if($1>32)bad=1; n++}END{exit!(n==4&&!bad)}' <<<"$busy"; then
  echo 'Selected GPUs occupied; refusing start' >&2; exit 2
fi
apps=$(nvidia-smi -i "$gpus" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "${apps//[[:space:]]/}" ]] || { echo 'Selected GPUs have compute processes; refusing start' >&2; exit 2; }
"$python" -I -S - "$port" <<'PY'
import socket,sys
with socket.socket() as s:
    try:s.bind(('127.0.0.1',int(sys.argv[1])))
    except OSError:raise SystemExit('Port is busy; no service stopped')
PY
while IFS='=' read -r name _; do
  case "$name" in TASK3_*|TASK4_*|TASK7_*|VLLM_*|NCCL_*|FLASHINFER_*|CUTE_DSL_*|PYTORCH_CUDA_ALLOC_CONF) unset "$name" ;; esac
done < <(env)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpus"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$(dirname "$python"):$CUDA_HOME/bin:$PATH"
unset PYTHONPATH
if [[ -n "${MODEL_API_KEY:-}" ]]; then export VLLM_API_KEY="$MODEL_API_KEY"; fi
cd "$root"
mkdir -p results/profiles
exec "${cmd[@]}"

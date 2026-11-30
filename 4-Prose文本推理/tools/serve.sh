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
run="${PROSE_RUN_DIR:-$root/results/run-$(date -u +%Y%m%dT%H%M%SZ)-$$}"
[[ "$python" == /* && "$model" == /* && "$run" == /* ]] || { echo 'Python, model and run directory must be absolute paths' >&2; exit 2; }
[[ "$gpus" =~ ^[0-3],[0-3],[0-3],[0-3]$ ]] || { echo 'This assignment permits only physical GPU IDs 0,1,2,3' >&2; exit 2; }
IFS=, read -r g0 g1 g2 g3 <<<"$gpus"
[[ "$g0" != "$g1" && "$g0" != "$g2" && "$g0" != "$g3" && "$g1" != "$g2" && "$g1" != "$g3" && "$g2" != "$g3" ]] || { echo 'Duplicate physical GPU IDs rejected' >&2; exit 2; }
[[ "$port" =~ ^[0-9]+$ && ${#port} -le 5 ]] && ((10#$port>=1024 && 10#$port<=65535)) || { echo 'Port must be 1024..65535' >&2; exit 2; }
port=$((10#$port))
[[ ! -e "$run" && ! -L "$run" ]] || { echo 'Run directory already exists; choose a new PROSE_RUN_DIR' >&2; exit 2; }
# A minimal environment prevents Python startup hooks and old B12X, torch,
# Triton, NCCL or vLLM tuning from changing this configuration silently.
clean=(env -i)
for name in HOME USER LOGNAME LANG LC_ALL LD_LIBRARY_PATH CUDA_PATH CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH CC CXX; do
  if [[ -n "${!name:-}" ]]; then clean+=("$name=${!name}"); fi
done
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
clean+=("PATH=$(dirname "$python"):$cuda_home/bin:${PATH:-/usr/bin:/bin}"
  "CUDA_HOME=$cuda_home" "CUDA_DEVICE_ORDER=PCI_BUS_ID" "CUDA_VISIBLE_DEVICES=$gpus"
  PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1)
cmd=("$python" "$(dirname "$python")/vllm" serve "$model"
  --tensor-parallel-size 4 --host 127.0.0.1 --port "$port"
  --served-model-name deepseek-v4-flash --moe-backend b12x
  --enable-batch-sharded-sampling
  --speculative-config '{"method":"dspark","num_speculative_tokens":2}'
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$run/profiles\",\"ignore_frontend\":true,\"torch_profiler_use_gzip\":true,\"torch_profiler_with_stack\":false,\"capture_torch_profiler\":false,\"max_iterations\":8}")
if [[ "$mode" == --dry-run ]]; then
  printf 'Run directory: %s\n' "$run"
  printf '%q ' "${clean[@]}" "${cmd[@]}"
  printf '\nDedicated compile caches will be created only with --execute; API key is never printed.\n'
  exit 0
fi
runtime_check=$("${clean[@]}" "$python" -I "$root/tools/prepare_runtime.py" --root "$root")
# Selected physical GPUs only. Refuse existing processes/memory; never kill jobs.
busy=$("${clean[@]}" nvidia-smi -i "$gpus" --query-gpu=memory.used --format=csv,noheader,nounits)
if ! awk '{if($1>32)bad=1; n++}END{exit!(n==4&&!bad)}' <<<"$busy"; then
  echo 'Selected GPUs occupied; refusing start' >&2; exit 2
fi
apps=$("${clean[@]}" nvidia-smi -i "$gpus" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "${apps//[[:space:]]/}" ]] || { echo 'Selected GPUs have compute processes; refusing start' >&2; exit 2; }
"${clean[@]}" "$python" -I -S - "$port" <<'PY'
import socket,sys
with socket.socket() as s:
    try:s.bind(('127.0.0.1',int(sys.argv[1])))
    except OSError:raise SystemExit('Port is busy; no service stopped')
PY
mkdir -p "$(dirname "$run")"
mkdir "$run"
mkdir -p "$run/profiles" "$run/tmp" "$run/cache/xdg" "$run/cache/cuda" "$run/cache/triton" "$run/cache/torch-extensions" "$run/cache/b12x" "$run/cache/flashinfer" "$run/cache/vllm"
clean+=("TMPDIR=$run/tmp" "XDG_CACHE_HOME=$run/cache/xdg" "CUDA_CACHE_PATH=$run/cache/cuda"
  "TRITON_CACHE_DIR=$run/cache/triton" "TORCH_EXTENSIONS_DIR=$run/cache/torch-extensions"
  "B12X_COMPILE_CACHE_DIR=$run/cache/b12x" "FLASHINFER_WORKSPACE_BASE=$run/cache/flashinfer"
  "VLLM_CACHE_ROOT=$run/cache/vllm")
printf '%s\n' "$runtime_check" > "$run/runtime-check.txt"
"${clean[@]}" "$python" -I -S - "$run" "${cmd[@]}" <<'PY'
import json,os,sys
from pathlib import Path
(Path(sys.argv[1])/'launch.json').write_text(json.dumps({'command':sys.argv[2:],'environment':dict(os.environ),'physical_gpus':os.environ['CUDA_VISIBLE_DEVICES'],'readiness_or_performance_verified':False},indent=2)+'\n')
PY
# Credentials are added after the non-secret environment receipt was saved.
if [[ -n "${MODEL_API_KEY:-}" ]]; then clean+=("VLLM_API_KEY=$MODEL_API_KEY"); fi
cd "$root"
printf 'Starting Prose; launch receipt and isolated caches: %s\n' "$run"
exec "${clean[@]}" "${cmd[@]}"

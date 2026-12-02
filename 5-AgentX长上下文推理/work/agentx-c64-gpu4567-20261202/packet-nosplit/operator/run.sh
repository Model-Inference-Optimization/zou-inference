#!/usr/bin/env bash
set -euo pipefail
# Root schedules this only after GPU4-7 are drained. No process/service operations.
packet_gate_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
packet_gate_python=/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python
if [[ $# -lt 1 ]]; then
  echo 'Usage: bash run.sh /home/zoujiarui/aiinfra/task4/results/UNIQUE [gate flags]' >&2
  exit 2
fi
packet_gate_output=$1
shift
if [[ -e "$packet_gate_output" ]]; then
  echo 'Refusing existing result directory' >&2
  exit 2
fi
mkdir -p -- "$packet_gate_output"
exec env -i PATH="$(dirname -- "$packet_gate_python"):/usr/bin:/bin" \
  HOME="$HOME" LANG=C.UTF-8 CUDA_VISIBLE_DEVICES=4,5,6,7 \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$packet_gate_dir" \
  TASK4_RUNTIME=0 NCCL_PROTO=Simple NCCL_MIN_NCHANNELS=16 NCCL_MAX_NCHANNELS=16 \
  NCCL_DEBUG=WARN TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  TMPDIR="$packet_gate_output" TORCH_EXTENSIONS_DIR="$packet_gate_output/extensions" \
  "$packet_gate_python" -B -m torch.distributed.run --standalone --nproc-per-node=4 \
  --redirects 3 --log-dir "$packet_gate_output/worker-logs" \
  "$packet_gate_dir/gate.py" --run-gpu --output-dir "$packet_gate_output" "$@"

#!/usr/bin/env bash
set -euo pipefail
TASK3_ROOT=/home/zoujiarui/aiinfra/task3
TASK3_FP8_ROOT="$TASK3_ROOT/runtime/patches/agrs_fp8_research"
TASK3_PYTHON="$TASK3_ROOT/runtime/venvs/vllm-nightly-be47189f3/bin/python"
TASK3_FP8_PORT="${TASK3_FP8_MASTER_PORT:-29866}"
TASK3_FP8_RESULT="${1:?Supply a new absolute result directory inside agrs_fp8_research}"
shift
"$TASK3_PYTHON" - "$TASK3_FP8_RESULT" "$TASK3_FP8_ROOT" "$TASK3_FP8_PORT" <<'PY'
from pathlib import Path
import socket,sys
result,root,port=Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve(),int(sys.argv[3])
if not result.is_relative_to(root) or result.exists():raise SystemExit("Use a NEW result path inside the isolated FP8 directory")
with socket.socket() as s:s.bind(("127.0.0.1",port))
PY
TASK3_FP8_BUSY="$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid,process_name --format=csv,noheader,nounits)"
if [[ -n "$TASK3_FP8_BUSY" ]]; then
  printf "%s\n" "$TASK3_FP8_BUSY" >&2
  exit 2
fi
if pgrep -u "$(id -u)" -af "[v]llm serve|[v]llm.entrypoints|[r]un_workload|[b]ench.sh|[p]erf.py|[p]robe_distributed_fp8.py"; then
  exit 3
fi
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CPATH="$TASK3_ROOT/runtime/python-dev/root/usr/include/python3.12${CPATH:+:$CPATH}"
cd "$TASK3_ROOT"
exec "$TASK3_PYTHON" -m torch.distributed.run --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 --master-port="$TASK3_FP8_PORT" "$TASK3_FP8_ROOT/probe_distributed_async_fp8.py" --run-gpu --output-dir "$TASK3_FP8_RESULT" "$@"

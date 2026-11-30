#!/usr/bin/env bash
set -euo pipefail
TASK3_ROOT=/home/zoujiarui/aiinfra/task4
TASK3_GRAPH_ROOT="$TASK3_ROOT/runtime/patches/agrs_graph_overlap_research"
TASK3_GRAPH_PYTHON="$TASK3_ROOT/runtime/venvs/vllm-nightly-be47189f3/bin/python"
TASK3_GRAPH_PORT="${TASK3_GRAPH_MASTER_PORT:-29873}"
TASK3_GRAPH_OUTPUT="${1:?Supply a NEW absolute output directory under agrs_graph_overlap_research}"
shift
"$TASK3_GRAPH_PYTHON" - "$TASK3_GRAPH_OUTPUT" "$TASK3_GRAPH_ROOT" "$TASK3_GRAPH_PORT" <<'PY'
from pathlib import Path
import socket, sys
result, root, port = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), int(sys.argv[3])
if not result.is_relative_to(root) or result.exists():
    raise SystemExit("Output must be a NEW path under the graph candidate directory")
with socket.socket() as probe:
    probe.bind(("127.0.0.1", port))
PY
TASK3_GRAPH_BUSY="$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid,process_name --format=csv,noheader,nounits)"
if [[ -n "$TASK3_GRAPH_BUSY" ]]; then
    printf "%s\n" "$TASK3_GRAPH_BUSY" >&2
    exit 2
fi
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_MODULE_LOADING=EAGER
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
export PATH="$TASK3_ROOT/runtime/venvs/vllm-nightly-be47189f3/bin:$PATH"
export CPATH="$TASK3_ROOT/runtime/python-dev/root/usr/include:$TASK3_ROOT/runtime/python-dev/root/usr/include/python3.12${CPATH:+:$CPATH}"
export XDG_CACHE_HOME="$TASK3_ROOT/runtime/cache/graph-overlap"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export B12X_COMPILE_CACHE_DIR="$TASK3_ROOT/runtime/cache/graph-overlap/b12x"
export CUDA_CACHE_PATH="$TASK3_ROOT/runtime/cache/graph-overlap/cuda"
export TRITON_CACHE_DIR="$TASK3_ROOT/runtime/cache/graph-overlap/triton"
export TORCH_EXTENSIONS_DIR="$TASK3_ROOT/runtime/cache/graph-overlap/torch-extensions"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$B12X_COMPILE_CACHE_DIR" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" "$TORCH_EXTENSIONS_DIR"
cd "$TASK3_ROOT"
exec timeout --foreground 1200s "$TASK3_GRAPH_PYTHON" -m torch.distributed.run \
    --nnodes=1 --nproc-per-node=4 --master-addr=127.0.0.1 \
    --master-port="$TASK3_GRAPH_PORT" "$TASK3_GRAPH_ROOT/gpu_qualification.py" \
    --run-gpu --output-dir "$TASK3_GRAPH_OUTPUT" "$@"

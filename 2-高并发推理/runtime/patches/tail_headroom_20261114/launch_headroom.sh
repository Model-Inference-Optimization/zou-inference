#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/zoujiarui/aiinfra/task3
VLLM=${TASK3_VLLM_BIN:-/home/zoujiarui/aiinfra/.venv/bin/vllm}
RUNTIME_SITE_PACKAGES=${TASK3_RUNTIME_SITE_PACKAGES-$ROOT/runtime/site-packages}
MODEL=/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731
PORT=8001
GPU_IDS=4,5,6,7
MAX_BATCHED_TOKENS=${TASK3_MAX_BATCHED_TOKENS:-4096}
MAX_SEQS=${TASK3_MAX_SEQS:-32}
BLOCK_SIZE=${TASK3_BLOCK_SIZE:-256}
TP_SIZE=${TASK3_TP_SIZE:-1}
DP_SIZE=${TASK3_DP_SIZE:-4}
ENABLE_EP=${TASK3_ENABLE_EP:-1}
COMPILATION_CONFIG=${TASK3_COMPILATION_CONFIG:-}
NO_FLASHINFER_AUTOTUNE=${TASK3_NO_FLASHINFER_AUTOTUNE:-0}
KV_OFFLOAD_GIB=${TASK3_KV_OFFLOAD_GIB:-96}
SPARSE_INDEXER_MAX_LOGITS_MB=${TASK3_SPARSE_INDEXER_MAX_LOGITS_MB:-512}
MOE_BACKEND=${TASK3_MOE_BACKEND:-auto}
ENABLE_PROFILER=${TASK3_ENABLE_PROFILER:-0}
SPEC_METHOD=${TASK3_SPEC_METHOD:-}
SPEC_TOKENS=${TASK3_SPEC_TOKENS:-3}
SPEC_SAMPLE=${TASK3_SPEC_SAMPLE:-probabilistic}
DISABLE_EAGLE_BLOCK_DROP=${TASK3_DISABLE_EAGLE_BLOCK_DROP:-0}
ENABLE_DBO=${TASK3_ENABLE_DBO:-0}
ALLOW_UNSUPPORTED_DBO_SPEC=${TASK3_ALLOW_UNSUPPORTED_DBO_SPEC:-0}
DBO_DECODE_THRESHOLD=${TASK3_DBO_DECODE_TOKEN_THRESHOLD:-32}
DBO_PREFILL_THRESHOLD=${TASK3_DBO_PREFILL_TOKEN_THRESHOLD:-512}
ADAPTIVE=${TASK3_ADAPTIVE_SM120:-0}
if [[ "${TASK3_NATIVE_ADAPTIVE:-0}" == 1 ]]; then ADAPTIVE=1; fi
ADAPTIVE_PROFILE_CONTEXT=${TASK3_ADAPTIVE_PROFILE_CONTEXT_LEN:-131072}
SPEC_ADAPTIVE_VERIFICATION=${TASK3_SPEC_ADAPTIVE_VERIFICATION:-$ADAPTIVE}
REJECTION_SAMPLE=${TASK3_REJECTION_SAMPLE:-}
GPU_MEMORY_UTILIZATION=${TASK3_GPU_MEMORY_UTILIZATION:-0.95}
AUTOTUNE_DIR=${TASK3_FLASHINFER_AUTOTUNE_DIR:-}
PYTHON_INCLUDE_ROOT=${TASK3_PYTHON_INCLUDE_ROOT:-$ROOT/runtime/python-dev/root/usr/include}
WORKER_CLS=${TASK3_WORKER_CLS:-}
ENFORCE_EAGER=${TASK3_ENFORCE_EAGER:-0}
LAUNCH_DRY_RUN=${TASK3_LAUNCH_DRY_RUN:-0}
WORKER_EXTENSION_CLS=${TASK3_WORKER_EXTENSION_CLS:-}
WORKER_EXTENSION_DIR=${TASK3_WORKER_EXTENSION_DIR:-}
if [[ -n "$AUTOTUNE_DIR" && "$AUTOTUNE_DIR" != "$ROOT/"* ]]; then
  printf 'Autotune directory must be inside task3.\n' >&2
  exit 2
fi
if [[ ! "$SPARSE_INDEXER_MAX_LOGITS_MB" =~ ^[0-9]+$ ]] ||
   (( SPARSE_INDEXER_MAX_LOGITS_MB < 16 || SPARSE_INDEXER_MAX_LOGITS_MB > 2048 )); then
  printf 'Sparse indexer logits budget must be an integer from 16 to 2048 MiB.\\n' >&2
  exit 2
fi

if [[ "$LAUNCH_DRY_RUN" != 1 ]]; then
busy_gpu="$({
  nvidia-smi -i "$GPU_IDS" --query-gpu=index,memory.used --format=csv,noheader,nounits |
    awk -F',' '$1 + 0 >= 4 && $1 + 0 <= 7 && $2 + 0 != 0 {print $1 ":" $2}'
} || true)"
if [[ -n "$busy_gpu" ]]; then
  printf 'Refusing to start: GPU memory is already in use: %s\n' "$busy_gpu" >&2
  exit 2
fi
if ss -ltnH | awk -v port=":${PORT}" '$4 ~ port "$" {found=1} END {exit !found}'; then
  printf 'Refusing to start: port %s is already listening\n' "$PORT" >&2
  exit 2
fi

fi

# Remove inherited tuning from interactive shells or prior services. The baseline
# below declares every non-default task3 setting explicitly.
while IFS='=' read -r name _; do
  case "$name" in
    VLLM_*|NCCL_*|CUDA_*|PYTORCH_CUDA_ALLOC_CONF|FLASHINFER_*|CUTE_DSL_*)
      unset "$name"
      ;;
  esac
done < <(env)
# Task3-owned explicit communication experiments; inherited NCCL remains cleared.
if [[ -n "${TASK3_NCCL_PROTO:-}" ]]; then
  case "$TASK3_NCCL_PROTO" in Simple|LL|LL128|LL128,Simple|Simple,LL128) ;;
    *) printf 'Unsupported task3 NCCL protocol selection\n' >&2; exit 2 ;;
  esac
  export NCCL_PROTO="$TASK3_NCCL_PROTO"
fi
for task3_channels_name in TASK3_NCCL_MIN_NCHANNELS TASK3_NCCL_MAX_NCHANNELS; do
  task3_channels_value=${!task3_channels_name:-}
  if [[ -n "$task3_channels_value" ]]; then
    if [[ ! "$task3_channels_value" =~ ^[1-9][0-9]*$ ]] ||
       (( task3_channels_value > 64 )); then
      printf 'Task3 NCCL channels must be integers from 1 to 64\n' >&2; exit 2
    fi
    export "${task3_channels_name#TASK3_}=$task3_channels_value"
  fi
done
if [[ -n "${TASK3_NCCL_MIN_NCHANNELS:-}" && -n "${TASK3_NCCL_MAX_NCHANNELS:-}" ]] &&
   (( TASK3_NCCL_MIN_NCHANNELS > TASK3_NCCL_MAX_NCHANNELS )); then
  printf 'Task3 NCCL minimum channels exceeds maximum\n' >&2; exit 2
fi
if [[ "${TASK3_ENABLE_DEV_RPC:-0}" == 1 ]]; then
  export VLLM_SERVER_DEV_MODE=1
fi
if [[ -n "${TASK3_FLASHINFER_WORKSPACE_BASE:-}" ]]; then
  if [[ "$TASK3_FLASHINFER_WORKSPACE_BASE" != "$ROOT/"* ]]; then
    printf 'FlashInfer workspace must be inside task3\n' >&2; exit 2
  fi
  export FLASHINFER_WORKSPACE_BASE="$TASK3_FLASHINFER_WORKSPACE_BASE"
fi
export VLLM_SPARSE_INDEXER_MAX_LOGITS_MB="$SPARSE_INDEXER_MAX_LOGITS_MB"
if [[ "$WORKER_CLS" == dynamic_batch_research.online_research.worker.OnlineDynamicGPUWorker || "$WORKER_CLS" == dynamic_batch_research.admission_buckets.worker.AdmittedBucketDynamicGPUWorker ]]; then
  # Native worker phase/state RPC for this loopback-only research service.
  export VLLM_SERVER_DEV_MODE=1
fi
if [[ "$WORKER_CLS" == dynamic_batch_research.admission_buckets.worker.AdmittedBucketDynamicGPUWorker ]]; then
  export TASK3_DYNAMIC_CAPACITY_LIMIT="${TASK3_DYNAMIC_CAPACITY_LIMIT:-8}"
  export TASK3_DYNAMIC_RUNTIME_RESERVE_BYTES="${TASK3_DYNAMIC_RUNTIME_RESERVE_BYTES:-2147483648}"
  export TASK3_DYNAMIC_ONLINE_CONTEXT_BUCKET="${TASK3_DYNAMIC_ONLINE_CONTEXT_BUCKET:-16384}"
  export TASK3_DYNAMIC_ADMIT_GUARD_BYTES="${TASK3_DYNAMIC_ADMIT_GUARD_BYTES:-536870912}"
  export TASK3_DYNAMIC_ADMIT_RETAINED_LOCAL_BYTES_PER_ROW="${TASK3_DYNAMIC_ADMIT_RETAINED_LOCAL_BYTES_PER_ROW:-65536}"
  export TASK3_DYNAMIC_ADMIT_TRANSIENT_LOCAL_BYTES_PER_ROW="${TASK3_DYNAMIC_ADMIT_TRANSIENT_LOCAL_BYTES_PER_ROW:-131072}"
  export TASK3_DYNAMIC_ADMIT_TRANSIENT_GLOBAL_BYTES_PER_ROW="${TASK3_DYNAMIC_ADMIT_TRANSIENT_GLOBAL_BYTES_PER_ROW:-32768}"
  export TASK3_DYNAMIC_ADMIT_LANE_OVERHEAD_BYTES="${TASK3_DYNAMIC_ADMIT_LANE_OVERHEAD_BYTES:-16777216}"
fi
# Configure module loading after inherited CUDA/VLLM flags were cleared.
# Async collectives can otherwise wait for a peer blocked in first module load.
CUDA_MODULE_MODE=${TASK3_CUDA_MODULE_LOADING:-}
DEEP_GEMM_WARMUP_MODE=${TASK3_DEEP_GEMM_WARMUP:-}
if [[ -n "$CUDA_MODULE_MODE" ]]; then
  case "$CUDA_MODULE_MODE" in EAGER|LAZY) ;; *) printf 'Invalid task3 CUDA module mode\n' >&2; exit 2 ;; esac
  export CUDA_MODULE_LOADING="$CUDA_MODULE_MODE"
fi
if [[ -n "$DEEP_GEMM_WARMUP_MODE" ]]; then
  case "$DEEP_GEMM_WARMUP_MODE" in full|relax|skip) ;; *) printf 'Invalid task3 DeepGEMM warmup mode\n' >&2; exit 2 ;; esac
  export VLLM_DEEP_GEMM_WARMUP="$DEEP_GEMM_WARMUP_MODE"
fi
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
export VLLM_ENGINE_READY_TIMEOUT_S=1800
if [[ "$SPEC_ADAPTIVE_VERIFICATION" == 1 ]]; then
  export VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN="$ADAPTIVE_PROFILE_CONTEXT"
fi
if [[ -n "$AUTOTUNE_DIR" ]]; then
  export FLASHINFER_AUTOTUNE_DIR="$AUTOTUNE_DIR"
fi
export PYTHONPATH="$ROOT/runtime"
if [[ "$WORKER_CLS" == dynamic_batch_research.executor.worker.DynamicGPUWorker || "$WORKER_CLS" == dynamic_batch_research.online_research.worker.OnlineDynamicGPUWorker || "$WORKER_CLS" == dynamic_batch_research.admission_buckets.worker.AdmittedBucketDynamicGPUWorker ]]; then
  export PYTHONPATH="$PYTHONPATH:$ROOT/runtime/patches"
fi
if [[ -n "$RUNTIME_SITE_PACKAGES" ]]; then
  export PYTHONPATH="$PYTHONPATH:$RUNTIME_SITE_PACKAGES"
fi
if [[ -n "$WORKER_EXTENSION_DIR" ]]; then
  if [[ "$WORKER_EXTENSION_DIR" != "$ROOT/"* || ! -d "$WORKER_EXTENSION_DIR" ]]; then
    printf "Worker extension directory must exist inside task3.\n" >&2
    exit 2
  fi
  export PYTHONPATH="$PYTHONPATH:$WORKER_EXTENSION_DIR"
fi
if [[ -f "$PYTHON_INCLUDE_ROOT/python3.12/Python.h" ]]; then
  if [[ "$PYTHON_INCLUDE_ROOT" != "$ROOT/"* ]]; then
    printf "Python include root must be inside task3.\n" >&2
    exit 2
  fi
  export CPATH="$PYTHON_INCLUDE_ROOT/python3.12:$PYTHON_INCLUDE_ROOT"
fi
export PATH="$(dirname "$VLLM"):$PATH"

run_id="$(date -u +%Y%m%dT%H%M%SZ)-tp${TP_SIZE}-dp${DP_SIZE}-ep${ENABLE_EP}-${MOE_BACKEND}-offload${KV_OFFLOAD_GIB}-mbt${MAX_BATCHED_TOKENS}-blk${BLOCK_SIZE}-logits${SPARSE_INDEXER_MAX_LOGITS_MB}m-adapt${SPEC_ADAPTIVE_VERIFICATION}"
run_dir="$ROOT/results/service-runs/$run_id"

cmd=(
  "$VLLM" serve "$MODEL"
  --host 127.0.0.1
  --port "$PORT"
  --served-model-name deepseek-v4-flash
  --trust-remote-code
  --distributed-executor-backend mp
  --tensor-parallel-size "$TP_SIZE"
  --data-parallel-size "$DP_SIZE"
  --kv-cache-dtype fp8
  --block-size "$BLOCK_SIZE"
  --enable-prefix-caching
  --enable-chunked-prefill
  --enable-prompt-tokens-details
  --max-model-len 132099
  --max-num-seqs "$MAX_SEQS"
  --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --attention_config.indexer_kv_dtype fp8
  --attention-backend FLASHINFER_MLA_SPARSE_DSV4
  --moe-backend "$MOE_BACKEND"
  --disable-uvicorn-access-log
)
if [[ -n "${TASK3_API_SERVER_COUNT:-}" ]]; then
  if [[ ! "$TASK3_API_SERVER_COUNT" =~ ^[1-4]$ ]]; then
    printf 'Task3 API server count must be 1 through 4\n' >&2; exit 2
  fi
  cmd+=(--api-server-count "$TASK3_API_SERVER_COUNT")
fi
if [[ -n "$WORKER_CLS" ]]; then
  cmd+=(--worker-cls "$WORKER_CLS")
fi
if [[ "$ENFORCE_EAGER" == 1 ]]; then
  cmd+=(--enforce-eager)
fi
if [[ -n "$WORKER_EXTENSION_CLS" ]]; then
  cmd+=(--worker-extension-cls "$WORKER_EXTENSION_CLS")
fi
if [[ "$ENABLE_EP" == 1 ]]; then
  cmd+=(--enable-expert-parallel)
fi
if [[ "$ALLOW_UNSUPPORTED_DBO_SPEC" == 1 ]]; then
  export TASK3_ALLOW_UNSUPPORTED_DBO_SPEC=1
fi
if [[ "$ENABLE_DBO" == 1 ]]; then
  export VLLM_USE_V2_MODEL_RUNNER=1
  export VLLM_DBO_COMM_SMS="${TASK3_DBO_COMM_SMS:-0}"
  cmd+=(--enable-dbo
    --dbo-decode-token-threshold "$DBO_DECODE_THRESHOLD"
    --dbo-prefill-token-threshold "$DBO_PREFILL_THRESHOLD")
fi
if [[ -n "$COMPILATION_CONFIG" ]]; then
  cmd+=(--compilation-config "$COMPILATION_CONFIG")
fi
if [[ "$NO_FLASHINFER_AUTOTUNE" == 1 ]]; then
  cmd+=(--no-enable-flashinfer-autotune)
fi
if [[ -n "$SPEC_METHOD" ]]; then
  spec_json=$(/usr/bin/python3 -S - "$SPEC_METHOD" "$SPEC_TOKENS" "$SPEC_SAMPLE" "$DISABLE_EAGLE_BLOCK_DROP" "$SPEC_ADAPTIVE_VERIFICATION" "$REJECTION_SAMPLE" <<'PY'
import json
import sys
config = {
    "method": sys.argv[1],
    "num_speculative_tokens": int(sys.argv[2]),
    "draft_sample_method": sys.argv[3],
    "disable_eagle_block_drop": bool(int(sys.argv[4])),
}
if bool(int(sys.argv[5])):
    config["enable_adaptive_verification"] = True
    config["rejection_sample_method"] = sys.argv[6] or "block"
elif sys.argv[6]:
    config["rejection_sample_method"] = sys.argv[6]
print(json.dumps(config))
PY
)
  cmd+=(--speculative-config "$spec_json")
fi
if [[ "$KV_OFFLOAD_GIB" != 0 ]]; then
  cmd+=(--kv-offloading-backend native --kv-offloading-size "$KV_OFFLOAD_GIB")
fi
if [[ "$ENABLE_PROFILER" == 1 ]]; then
  profiler_config=$(/usr/bin/python3 -S - "$ROOT/results/profiles" <<'PY'
import json
import sys
print(json.dumps({
    "profiler": "torch",
    "torch_profiler_dir": sys.argv[1],
    "ignore_frontend": True,
    "torch_profiler_activities": ["CPU", "CUDA"],
    "torch_profiler_with_stack": False,
    "torch_profiler_record_shapes": False,
    "torch_profiler_with_memory": False,
    "torch_profiler_with_flops": False,
    "torch_profiler_use_gzip": True,
    "capture_torch_profiler": False,
    "delay_iterations": 0,
    "max_iterations": 8,
}))
PY
)
  cmd+=(--profiler-config "$profiler_config")
fi

if [[ "$LAUNCH_DRY_RUN" == 1 ]]; then
  /usr/bin/python3 -S - "${cmd[@]}" <<'DRY_RUN_PY'
import json, os, sys
keys = [k for k in os.environ if k.startswith("TASK3_")]
keys += [k for k in ("CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "VLLM_DEEP_GEMM_WARMUP", "PYTHONPATH", "VLLM_SERVER_DEV_MODE", "NCCL_PROTO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS") if k in os.environ]
print(json.dumps({"dry_run": True, "service_started": False, "gpu_probe": False,
                  "command": sys.argv[1:], "environment": {k:os.environ[k] for k in keys}}))
DRY_RUN_PY
  exit 0
fi
mkdir -p "$run_dir"
if [[ "$WORKER_CLS" == dynamic_batch_research.executor.worker.DynamicGPUWorker || "$WORKER_CLS" == dynamic_batch_research.online_research.worker.OnlineDynamicGPUWorker || "$WORKER_CLS" == dynamic_batch_research.admission_buckets.worker.AdmittedBucketDynamicGPUWorker ]]; then
  export TASK3_DYNAMIC_COSTS_SOURCE_PATH="$TASK3_DYNAMIC_COSTS_JSON"
  /usr/bin/python3 -S - "$TASK3_DYNAMIC_COSTS_JSON" "$run_dir/dynamic-costs.json" <<'PIN_COSTS_PY'
from pathlib import Path
import sys
source,target=map(Path,sys.argv[1:])
with target.open("xb") as stream:stream.write(source.read_bytes())
PIN_COSTS_PY
  export TASK3_DYNAMIC_COSTS_JSON="$run_dir/dynamic-costs.json"
  python3 "$ROOT/scripts/capture_service_metadata.py" "$run_dir/combination.capture.json" "$ROOT" "${cmd[@]}"
  /usr/bin/python3 -S "$ROOT/runtime/patches/dynamic_batch_research/executor/record_launch_metadata.py" \
    "$run_dir/combination.capture.json" "$run_dir/combination.json" "$WORKER_CLS"
else
  python3 "$ROOT/scripts/capture_service_metadata.py" "$run_dir/combination.json" "$ROOT" "${cmd[@]}"
fi


printf '%q ' "${cmd[@]}" > "$run_dir/command.txt"
printf '\n' >> "$run_dir/command.txt"
{
  printf 'run_id=%s\n' "$run_id"
  printf 'started_utc=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'runtime=%s\n' "$VLLM"
  printf 'vllm_version=%s\n' "$($VLLM --version)"
  printf 'model=%s\n' "$MODEL"
  printf 'cuda_visible_devices=%s\n' "$CUDA_VISIBLE_DEVICES"
  printf 'engine_ready_timeout_s=%s\n' "$VLLM_ENGINE_READY_TIMEOUT_S"
  printf 'cuda_module_loading=%s\n' "${CUDA_MODULE_LOADING:-default}"
  printf 'deep_gemm_warmup=%s\n' "${VLLM_DEEP_GEMM_WARMUP:-default}"
  printf 'pythonpath=%s\n' "$PYTHONPATH"
  printf 'cpath=%s\n' "${CPATH:-}"
  printf 'worker_cls=%s\n' "$WORKER_CLS"
  printf 'worker_extension=%s\n' "$WORKER_EXTENSION_CLS"
  printf 'flashinfer_autotune_dir=%s\n' "${FLASHINFER_AUTOTUNE_DIR:-default}"
  nvidia-smi -i "$GPU_IDS" --query-gpu=index,name,uuid,driver_version,memory.total --format=csv,noheader
} > "$run_dir/runtime.txt"

nohup "${cmd[@]}" > "$run_dir/service.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$run_dir/pid"
ln -sfn "$run_dir" "$ROOT/results/service-runs/current"
printf 'run_dir=%s\npid=%s\n' "$run_dir" "$pid"

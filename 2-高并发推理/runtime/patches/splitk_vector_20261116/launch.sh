#!/usr/bin/env bash
set -euo pipefail
root=/home/zoujiarui/aiinfra/task3
export DG_JIT_CACHE_DIR="$root/runtime/patches/splitk_vector_20261116/jit-cache"
exec bash <(sed 's@export TASK3_WORKER_EXTENSION_CLS=balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension@export TASK3_WORKER_EXTENSION_CLS=splitk_vector_20261116.extension.SplitKTransposeWorkerExtension@;s@export TASK3_COMBO_ID=balanced-prefill-fc1-k4-packet640-ep4@export TASK3_COMBO_ID=sota-splitk-transpose16@' "$root/runtime/patches/balanced_k4_packet_20261115/launch.sh") "$@"

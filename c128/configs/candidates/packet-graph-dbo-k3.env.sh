# Packet + dynamic batching + K3 + capture-local communication overlap.
# New worker required; source/eager/graph qualification is recorded per run.
source /home/zoujiarui/aiinfra/task3/configs/agrs-nightly-dbo-k3-fullgraph-offload96-preloaded.env.sh
export TASK3_COMBO_ID=packet-graph-dbo-k3
export TASK3_AGRS_GRAPH_OVERLAP=0
export TASK3_PACKET_GRAPH_OVERLAP=1
export TASK3_PACKED_FP8_FUSED=1
export TASK3_PACKED_FP8_FUSED_ROWS=128,256,512
export TASK3_DBO_ALIGN_TOKEN_MAPS=1
export TASK3_DBO_ALIGN_INPUTS=1
export TASK3_SPARSE_INDEXER_MAX_LOGITS_MB=512
export TASK3_NO_FLASHINFER_AUTOTUNE=1
export TASK3_API_SERVER_COUNT=1
export TASK3_WORKER_EXTENSION_DIR=/home/zoujiarui/aiinfra/task3/runtime/patches
export TASK3_WORKER_EXTENSION_CLS=packet_graph_overlap_research.integration.Task3PacketGraphWorkerExtension
export TASK3_NCCL_PROTO=Simple
export TASK3_NCCL_MIN_NCHANNELS=16
export TASK3_NCCL_MAX_NCHANNELS=16
export TASK3_ENABLE_PROFILER=1
export TASK3_LAUNCH_DRY_RUN=1

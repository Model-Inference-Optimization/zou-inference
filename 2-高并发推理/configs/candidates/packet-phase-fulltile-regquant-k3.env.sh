# Exact candidate: fulltile streams + M384 packet + FC1 register quantization.
source /home/zoujiarui/aiinfra/task3/runtime/patches/tail_headroom_20261114/candidate.env.sh
export TASK3_COMBO_ID=packet-phase-fulltile-regquant-k3-headroom3
export TASK3_MOE_PACKET_M384=1
export TASK3_MOE_PACKET_REGQUANT=1
export TASK3_MOE_PACKET_REGQUANT_GATE=${TASK3_MOE_PACKET_REGQUANT_GATE:-/home/zoujiarui/aiinfra/task3/results/controllers/moe-packet-regquant-gpu5-20261114-firstgate/summary.json}
export TASK3_PACKED_FP8_FUSED_ROWS=128,256,384,512
export TASK3_WORKER_EXTENSION_CLS=moe_fp8_packet_regquant_20261114.integration.Task3PacketFullTileRegquantWorkerExtension
export TASK3_LAUNCH_DRY_RUN=1

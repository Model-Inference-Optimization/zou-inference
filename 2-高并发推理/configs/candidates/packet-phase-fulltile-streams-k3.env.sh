# Joint long-prefill attention, packet transport, phase-selected overlap and K3.
source /home/zoujiarui/aiinfra/task3/configs/candidates/packet-phase-overlap-k3.env.sh
export TASK3_COMBO_ID=packet-phase-fulltile-streams-k3
export TASK3_SM120_C4_FULLTILE_STREAMS=1
export TASK3_WORKER_EXTENSION_CLS=fulltile_streams_research.extension.Task3PacketFullTileStreamsWorkerExtension
export TASK3_FLASHINFER_WORKSPACE_BASE=/home/zoujiarui/aiinfra/task3/runtime/cache/fulltile-gate
export MAX_JOBS=4
export TASK3_LAUNCH_DRY_RUN=1

# Phase-selected execution: overlap long prefill, retain whole decode batches.
source /home/zoujiarui/aiinfra/task3/configs/candidates/packet-graph-dbo-k3.env.sh
export TASK3_COMBO_ID=packet-phase-overlap-k3
export TASK3_PACKET_GRAPH_WHOLE_DECODE=1
export TASK3_DBO_DECODE_TOKEN_THRESHOLD=256
export TASK3_DBO_PREFILL_TOKEN_THRESHOLD=256
export TASK3_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"max_decode_cudagraph_capture_tokens":128}'

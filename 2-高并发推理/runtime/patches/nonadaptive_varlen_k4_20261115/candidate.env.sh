source /home/zoujiarui/aiinfra/task3/runtime/patches/phase_execution_20261114/candidate.env.sh
export TASK3_COMBO_ID=best-k3-combo-dspark-k4-varlen-capture
export TASK3_SPEC_METHOD=dspark
export TASK3_SPEC_TOKENS=4
export TASK3_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"max_decode_cudagraph_capture_requests":32,"max_decode_cudagraph_capture_tokens":160}'
export TASK3_WORKER_EXTENSION_CLS=nonadaptive_varlen_k4_20261115.extension.Task3K4WorkerExtension
export TASK3_RAGGED_PIPELINE=0
export TASK3_VLLM_BIN=/home/zoujiarui/aiinfra/task3/runtime/patches/nonadaptive_varlen_k4_20261115/vllm-wrapper.sh

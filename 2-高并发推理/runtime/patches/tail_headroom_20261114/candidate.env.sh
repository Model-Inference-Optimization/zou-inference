# Capacity headroom only: requests stay 131072 input + 1024 output.
source /home/zoujiarui/aiinfra/task3/configs/candidates/packet-phase-fulltile-streams-k3.env.sh
export TASK3_COMBO_ID=packet-phase-fulltile-k3-headroom3
export TASK3_LAUNCH_DRY_RUN=1
# Use this directory's launch_headroom.sh, whose only launcher argument change
# is --max-model-len 132096 -> 132099. The shared launcher is untouched.

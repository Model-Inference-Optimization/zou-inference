# Candidate image recipe: not built or GPU-portability-verified by this release.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv python3.12-dev build-essential ninja-build \
    git curl ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /home/zoujiarui/aiinfra/task3
COPY . /home/zoujiarui/aiinfra/task3/
RUN python3.12 -I container/verify_archive.py --root /home/zoujiarui/aiinfra/task3 \
    && python3.12 -I container/install_runtime.py
ENV C128_CANONICAL_CONTAINER=1 PYTHONNOUSERSITE=1
# Weights are intentionally absent; mount the official model directory read-only.
ENTRYPOINT ["/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python", "-I", "/home/zoujiarui/aiinfra/task3/container/launch.py"]

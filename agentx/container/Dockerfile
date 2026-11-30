# Build-only recipe; not built or GPU-portability-validated by this release.
FROM zou-c128:be47189f3
WORKDIR /home/zoujiarui/aiinfra/task4
COPY . /home/zoujiarui/aiinfra/task4/
RUN /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I container/verify_latest.py --dependencies
ENV AGENTX_CANONICAL_CONTAINER=1 PYTHONNOUSERSITE=1
ENTRYPOINT ["/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python", "-I", "/home/zoujiarui/aiinfra/task4/container/launch_latest.py"]

# AgentX K5, native PV and shared filesystem KV configuration.
FROM zou-c128:be47189f3
WORKDIR /home/zoujiarui/aiinfra/task4
COPY . /home/zoujiarui/aiinfra/task4/
RUN /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I container/verify_peak.py --dependencies
ENV AGENTX_CANONICAL_CONTAINER=1 PYTHONNOUSERSITE=1
ENTRYPOINT ["/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python", "-I", "/home/zoujiarui/aiinfra/task4/container/launch_peak.py"]

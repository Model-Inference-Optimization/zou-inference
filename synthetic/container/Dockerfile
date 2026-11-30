# Candidate recipe: CPU checked only; no GPU portability claim.
# Build ../c128 first. Both projects require the same fixed native runtime.
FROM zou-c128:be47189f3
WORKDIR /home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127
COPY source/work/ /home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127/
COPY source/dependency-sources/ /opt/synthetic-dependency-sources/
COPY container/launch.py container/check_capacity.py container/restore_dependencies.py container/dependency-manifest.json container/model-metadata.json /opt/synthetic/
RUN python3.12 -I /opt/synthetic/restore_dependencies.py \
    && /home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python -I /opt/synthetic/launch.py --check-dependencies
ENV SYN_CANONICAL_CONTAINER=1 PYTHONNOUSERSITE=1
ENTRYPOINT ["/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python", "-I", "/opt/synthetic/launch.py"]

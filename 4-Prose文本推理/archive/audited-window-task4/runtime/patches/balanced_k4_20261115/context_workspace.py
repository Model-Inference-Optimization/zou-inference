"""320K profile capacity adjustment; attention math and native sources unchanged."""
def install_context_workspace(worker):
    import json, sys
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as m
    config = worker.vllm_config
    if config.model_config.max_model_len != 327680:
        return {"changed": False}
    if m._flashinfer_dsv4_workspace_by_device:
        raise RuntimeError("Context workspace must be configured before allocation")
    previous = m._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE
    if previous != 128 * 1024 * 1024:
        raise RuntimeError("Unexpected native attention workspace capacity")
    m._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE = 512 * 1024 * 1024
    evidence = {"changed": True, "old_bytes": previous,
                "new_bytes": m._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,
                "max_model_len": config.model_config.max_model_len,
                "attention_math_changed": False}
    print("[task3-agentx-workspace] " + json.dumps(evidence), file=sys.stderr, flush=True)
    return evidence

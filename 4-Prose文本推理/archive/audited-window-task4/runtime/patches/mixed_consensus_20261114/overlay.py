"""Opt-in worker-startup overlay; never rewrites installed vLLM files."""
from hashlib import sha256
from pathlib import Path
import ast
import os

ROOT = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
SOURCE = ROOT / "v1/worker/gpu/dp_utils.py"
PIN = "7e4755b4d6ea47c777dfdd4db1446129bc24872db8e06ad6b18b5a0636eed39f"
OLD = """        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
"""
NEW = """        if _task3_mixed_dbo_decide(
            num_tokens_across_dp.tolist(),
            enabled=parallel_config.use_ubatching,
            num_ubatches=get_num_ubatches(parallel_config),
            threshold=parallel_config.dbo_prefill_token_threshold,
        ).split:
"""
_STATE = None

def transformed_source():
    raw = SOURCE.read_bytes()
    if sha256(raw).hexdigest() != PIN:
        raise RuntimeError("dp_utils changed; rebase mixed-consensus overlay")
    source = raw.decode()
    if source.count(OLD) != 1:
        raise RuntimeError("DP consensus anchor changed")
    return source.replace(OLD, NEW, 1)

def compiled_sync(namespace):
    # Compile ONLY this pinned function into existing module globals. The
    # module's dispatch function resolves this global at every model step.
    tree = ast.parse(transformed_source())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                and n.name == "sync_cudagraph_and_dp_padding")
    code = ast.Module(body=[ast.ImportFrom(module="__future__",
        names=[ast.alias(name="annotations")], level=0), node], type_ignores=[])
    local = {}
    exec(compile(ast.fix_missing_locations(code), str(SOURCE)+"::task3_mixed", "exec"),
         namespace, local)
    return local[node.name]

def install_worker(worker):
    global _STATE
    if _STATE is not None:
        return _STATE
    if os.environ.get("TASK3_MIXED_DBO_CONSENSUS") != "1":
        raise RuntimeError("Explicit mixed-consensus opt-in required")
    v = worker.vllm_config
    p, s, spec = v.parallel_config, v.scheduler_config, v.speculative_config
    if (p.data_parallel_size, p.tensor_parallel_size, p.pipeline_parallel_size,
        s.max_num_seqs, s.max_num_batched_tokens) != (4, 1, 1, 32, 8192):
        raise RuntimeError("Candidate only reviewed for DP4 TP1 PP1 seq32 budget8192")
    if (not p.enable_expert_parallel or not p.enable_dbo or p.num_ubatches != 2
            or p.enable_fault_tolerance):
        raise RuntimeError("Requires EP and native two-way DBO")
    if spec is None or spec.num_speculative_tokens != 3:
        raise RuntimeError("K3 required")
    if os.environ.get("TASK3_SPEC_ADAPTIVE_VERIFICATION") != "0":
        raise RuntimeError("This candidate requires native adaptive verification off")
    if os.environ.get("TASK3_SPARSE_ZERO_QUERY_NIGHTLY") != "1":
        raise RuntimeError("Reviewed zero-query sparse attention overlay is required")
    from vllm.v1.worker.gpu import dp_utils
    from .policy import decide
    if getattr(dp_utils.sync_cudagraph_and_dp_padding, "_task3_mixed_dbo", False):
        raise RuntimeError("Unexpected pre-existing mixed-consensus overlay")
    dp_utils.__dict__["_task3_mixed_dbo_decide"] = decide
    patched = compiled_sync(dp_utils.__dict__)
    patched._task3_mixed_dbo = True
    dp_utils.sync_cudagraph_and_dp_padding = patched
    _STATE = {"installed": True, "source_sha256": PIN, "pure_decode_max_rows": 128,
              "max_padding_ratio": "7/5", "empty_rank_split": False,
              "additional_collectives": 0, "GPU_qualified": False}
    return _STATE

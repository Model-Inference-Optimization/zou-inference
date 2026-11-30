"""CPU source/contracts only: never imports torch, triton or vLLM."""

import argparse
import ast
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import tp4_ep_bootstrap


def methods(tree, name):
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    return {node.name: node for node in cls.body if isinstance(node, ast.FunctionDef)}


def contract_tests(root):
    adapter = ast.parse((root / "tp4_ep_adapter.py").read_text())
    functions = methods(adapter, "Task7B12xTP4EPExperts")
    chosen = [functions[name] for name in ("_supports_parallel_config", "_supports_quant_scheme")]
    scope = {"_Base": SimpleNamespace(_supports_parallel_config=lambda config: "base"),
             "kMxfp4Static": "w4", "kMxfp8Dynamic": "a8"}
    for node in chosen:
        node.decorator_list = []
    exec(compile(ast.Module(chosen, type_ignores=[]), "contract", "exec"), scope)
    base = dict(use_ep=True, tp_size=1, dp_size=1, ep_size=4, use_all2all_kernels=False, pcp_size=1,
                sp_size=1, all2all_backend="allgather_reducescatter", enable_eplb=False)
    assert scope["_supports_parallel_config"](SimpleNamespace(**base))
    for key, invalid in (("tp_size", 2), ("dp_size", 2), ("ep_size", 2), ("use_all2all_kernels", True),
                         ("pcp_size", 2), ("sp_size", 2), ("enable_eplb", True),
                         ("all2all_backend", "deepep_low_latency")):
        assert not scope["_supports_parallel_config"](SimpleNamespace(**{**base, key: invalid})), key
    assert scope["_supports_parallel_config"](SimpleNamespace(use_ep=False)) == "base"
    assert scope["_supports_quant_scheme"]("w4", "a8")
    assert not scope["_supports_quant_scheme"]("w4", None)
    assert not scope["_supports_quant_scheme"]("nvfp4", "a8")
    remap = next(node for node in adapter.body if isinstance(node, ast.FunctionDef) and node.name == "_global_to_local_routes")
    assert not any(isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv)) for node in ast.walk(remap))
    for layout in ("linear", "round_robin"):
        partitions = [list(range(rank * 64, (rank + 1) * 64)) if layout == "linear"
                      else list(range(rank, 256, 4)) for rank in range(4)]
        for gid in (-3, -1, 0, 1, 63, 64, 255, 256, 999):
            total_weight = 0.0
            for owned in partitions:
                mapping = {global_id: local for local, global_id in enumerate(owned)}
                lid = mapping.get(gid, -1) if 0 <= gid < 256 else -1
                weight = 0.37 if 0 <= lid < 64 else 0.0
                total_weight += weight
                assert (lid >= 0) == (gid in owned)
            assert total_weight == (0.37 if 0 <= gid < 256 else 0.0)
    return 18


def source_tests(root, runtime):
    tp4_ep_bootstrap.validate_sources(runtime)
    adapter = methods(ast.parse((root / "tp4_ep_adapter.py").read_text()), "Task7B12xTP4EPExperts")
    native = methods(ast.parse((runtime / "vllm/model_executor/layers/fused_moe/b12x.py").read_text()), "B12xExperts")
    for name in ("apply", "workspace_shapes", "process_weights_after_loading"):
        assert [arg.arg for arg in adapter[name].args.args] == [arg.arg for arg in native[name].args.args], name
    config = ast.parse((runtime / "vllm/model_executor/layers/fused_moe/config.py").read_text())
    classes = {node.name: node for node in config.body if isinstance(node, ast.ClassDef)}
    for name, required in {
        "FusedMoEConfig": {"num_experts", "num_logical_experts", "experts_per_token", "num_local_experts", "hidden_dim", "intermediate_size", "activation", "device", "routing_method", "moe_parallel_config", "in_dtype", "router_logits_dtype"},
        "FusedMoEParallelConfig": {"tp_size", "pcp_size", "dp_size", "ep_size", "tp_rank", "pcp_rank", "dp_rank", "ep_rank", "sp_size", "use_ep", "all2all_backend", "enable_eplb"},
    }.items():
        available = {node.target.id for node in classes[name].body if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)}
        assert required <= available, (name, required - available)
    return 14


def bootstrap_tests():
    # A pure-Python stand-in confirms installation happens after native class
    # definition but before its importing oracle can bind B12xExperts.
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        (root / "native_fake.py").write_text("class Native: pass\n")
        spec = importlib.machinery.PathFinder.find_spec("native_fake", [str(root)])
        calls = []
        loader = tp4_ep_bootstrap._Loader(spec.loader)
        spec.loader = loader
        module = importlib.util.module_from_spec(spec)
        with patch.object(tp4_ep_bootstrap, "_install_adapter", lambda: calls.append(hasattr(module, "Native"))):
            loader.exec_module(module)
        assert calls == [True]
        (root / "pinned.py").write_text("source A")
        digest = __import__("hashlib").sha256((root / "pinned.py").read_bytes()).hexdigest()
        with patch.object(tp4_ep_bootstrap, "PINS", {"pinned.py": digest}):
            tp4_ep_bootstrap.validate_sources(root)
            (root / "pinned.py").write_text("source B")
            try:
                tp4_ep_bootstrap.validate_sources(root)
            except RuntimeError:
                pass
            else:
                raise AssertionError("changed source was accepted")
    return 3


def warmup_tests(root):
    import tp4_ep_warmup as warmup
    from types import SimpleNamespace as S
    assert warmup.warmup_counts([1,2,3,192,4096])==(1,2,3,192,4096)
    try:warmup.warmup_counts([64],4)
    except ValueError:pass
    else:raise AssertionError('DP4 scaling accepted')
    descriptors=lambda values:S(_capture_descs={'full':[S(num_tokens=n) for n in values]})
    par=S(enable_expert_parallel=True,data_parallel_size=1,tensor_parallel_size=4,pipeline_parallel_size=1,
          prefill_context_parallel_size=1,enable_eplb=False,enable_dbo=False)
    conf=S(parallel_config=par,compilation_config=S(compile_sizes=[256]))
    sched=S(max_num_batched_tokens=4096,max_num_scheduled_tokens=None)
    runner=S(cudagraph_manager=descriptors([1,64,192]),speculator=S(query_cudagraph_manager=descriptors([128])))
    worker=S(vllm_config=conf,scheduler_config=sched,model_runner=runner)
    assert warmup.worker_local_token_counts(worker,[32,64])==(1,32,64,128,192,256,4096)
    assert 16384 not in warmup.worker_local_token_counts(worker,[32,64])
    for key,bad in [('data_parallel_size',4),('tensor_parallel_size',1),('enable_dbo',True),('enable_eplb',True)]:
        old=getattr(par,key);setattr(par,key,bad)
        try:warmup.worker_local_token_counts(worker,[64])
        except ValueError:pass
        else:raise AssertionError('Bad topology accepted: '+key)
        setattr(par,key,old)
    return 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    for file in root.glob("*.py"):
        ast.parse(file.read_text(), filename=str(file))
    checks = contract_tests(root) + bootstrap_tests() + warmup_tests(root)
    if args.runtime:
        checks += source_tests(root, args.runtime)
    subprocess.run([sys.executable, str(root / "probe_tp4_ep.py"), "--self-test"], check=True)
    assert not any(name in sys.modules for name in ("torch", "triton", "vllm"))
    print(json.dumps({"status": "PASS", "source_and_contract_checks": checks,
                      "gpu_initialized": False, "runtime_pins_verified": bool(args.runtime)}))


if __name__ == "__main__":
    main()

"""Process-local task3 vLLM patches; disabled unless explicitly selected."""
from __future__ import annotations
import os
import sys

def _install_config_loader():
    if os.environ.get("TASK3_ENABLE_AGRS_ASYNC") != "1":
        return
    import importlib.abc
    import importlib.machinery
    from hashlib import sha256
    from pathlib import Path
    class Loader(importlib.machinery.SourceFileLoader):
        def get_code(self, fullname):
            raw = Path(self.path).read_bytes()
            if sha256(raw).hexdigest() != "573692a80364d5c373321754c6213b4792ae292ba6aea7d6573ae013c2c71ae9":
                raise RuntimeError("task3: config source changed; rebase AgRs patch")
            text = raw.decode()
            old = '            assert a2a_backend in [\n                "deepep_low_latency",'
            new = '            assert a2a_backend in [\n                "allgather_reducescatter",  # task3 async implementation\n                "deepep_low_latency",'
            if text.count(old) != 1:
                raise RuntimeError("task3: AgRs compatibility patch anchor mismatch")
            return compile(text.replace(old, new, 1), self.path, "exec", dont_inherit=True)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname != "vllm.config.vllm":
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            if spec is None or spec.origin is None:
                raise RuntimeError("task3: missing vllm config module")
            spec.loader = Loader(fullname, spec.origin)
            return spec
    sys.meta_path.insert(0, Finder())

def _install():
    if os.environ.get("TASK3_SCHEDULER_BUDGET_NODBO") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/scheduler_budget_nodbo_research/bootstrap.py"
        spec = importlib.util.spec_from_file_location("task3_scheduler_budget_nodbo_bootstrap", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] noDBO scheduler budget: {state}", file=sys.stderr, flush=True)
    if os.environ.get("TASK3_AGRS_ASYNC_NIGHTLY") == "1":
        if os.environ.get("TASK3_ENABLE_AGRS_ASYNC") == "1":
            raise RuntimeError("Do not combine old and nightly AgRs overlays")
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_nightly/bootstrap.py"
        spec = importlib.util.spec_from_file_location("task3_agrs_nightly_bootstrap", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] nightly AgRs: {state}", file=sys.stderr, flush=True)
    if os.environ.get("TASK3_MHC_SINGLE_PASS") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/mhc_research/mhc_single_pass.py"
        spec = importlib.util.spec_from_file_location("task3_mhc_single_pass", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()
    _install_config_loader()
    if os.environ.get("TASK3_ALLOW_UNSUPPORTED_DBO_SPEC") == "1":
        from vllm.config.vllm import VllmConfig
        original = VllmConfig._get_dbo_unsupported_features
        def patched(self):
            return [x for x in original(self) if x != "dual batch overlap with speculative decoding"]
        patched._task3_overlay = True
        VllmConfig._get_dbo_unsupported_features = patched
        print("[task3-overlay] DBO+spec config gate patched", file=sys.stderr, flush=True)
    if os.environ.get("TASK3_ENABLE_AGRS_ASYNC") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/agrs_async_v1.py"
        spec = importlib.util.spec_from_file_location("task3_agrs_async_v1", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        allow_graph = os.environ.get("TASK3_AGRS_ALLOW_CUDA_GRAPH") == "1"
        module.install(allow_cuda_graph=allow_graph)
        print(f"[task3-overlay] AgRs async installed; graph={allow_graph}", file=sys.stderr, flush=True)


    if os.environ.get("TASK3_DBO_RECURSIVE_MERGE") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/startup.py"
        spec = importlib.util.spec_from_file_location("task3_dbo_startup", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install_from_env()
    if os.environ.get("TASK3_ENABLE_B12X_EP_RESEARCH") == "1":
        import importlib.util
        version = os.environ.get("TASK3_B12X_EP_ADAPTER", "v1")
        if version not in ("v1", "v2"):
            raise ValueError("TASK3_B12X_EP_ADAPTER must be v1 or v2")
        filename = "b12x_ep_adapter_v2.py" if version == "v2" else "b12x_ep_adapter.py"
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/b12x_research/" + filename
        spec = importlib.util.spec_from_file_location("task3_b12x_ep", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        if version == "v2":
            # Keep a single class object across the planner and fusion imports.
            sys.modules["b12x_ep_adapter_v2"] = module
        module.install()
        planner_strategy = os.environ.get("TASK3_B12X_EP_PLANNER", "native")
        if planner_strategy != "native":
            if version != "v2":
                raise ValueError("Ownership planner requires B12X EP v2")
            planner_path = "/home/zoujiarui/aiinfra/task3/runtime/patches/b12x_research/planner_research/ownership_planner.py"
            planner_spec = importlib.util.spec_from_file_location("task3_b12x_ownership", planner_path)
            planner_module = importlib.util.module_from_spec(planner_spec)
            sys.modules[planner_spec.name] = planner_module
            planner_spec.loader.exec_module(planner_module)
            planner_module.install_on_expert_class(module.Task3B12xEPExpertsV2, global_experts=256, strategy=planner_strategy)
        if os.environ.get("TASK3_B12X_EP_FUSED_MAP") == "1":
            if version != "v2":
                raise ValueError("Mapped dynamic CUDA requires EP v2")
            fusion_dir = "/home/zoujiarui/aiinfra/task3/runtime/patches/b12x_research/fusion_research"
            if fusion_dir not in sys.path:
                sys.path.insert(0, fusion_dir)
            if os.environ.get("TASK3_B12X_EP_WARMUP_GLOBAL") == "1":
                from task3_b12x_global_model_integration import install as install_fused
            else:
                from task3_b12x_model_integration import install as install_fused
            install_fused()
        print(f"[task3-overlay] B12x EP {version} installed; planner={planner_strategy}; fused_map={os.environ.get('TASK3_B12X_EP_FUSED_MAP', '0')}", file=sys.stderr, flush=True)


    if os.environ.get("TASK3_AGRS_FP8_RESEARCH") == "1":
        if (os.environ.get("TASK3_ENABLE_B12X_EP_RESEARCH") != "1"
                or os.environ.get("TASK3_B12X_EP_ADAPTER") != "v2"
                or os.environ.get("TASK3_B12X_EP_FUSED_MAP") != "1"
                or os.environ.get("TASK3_B12X_EP_WARMUP_GLOBAL") != "1"):
            raise RuntimeError("FP8 AgRs requires EP v2 and global mapped-model warmup")
        import importlib.util
        fp8_dir = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_fp8_research"
        if fp8_dir not in sys.path:
            sys.path.insert(0, fp8_dir)
        fp8_spec = importlib.util.spec_from_file_location("task3_agrs_fp8_entry", fp8_dir + "/entry.py")
        fp8_module = importlib.util.module_from_spec(fp8_spec)
        sys.modules[fp8_spec.name] = fp8_module
        fp8_spec.loader.exec_module(fp8_module)
        fp8_module.install()
        print("[task3-overlay] source-local FP8 AgRs installed; BF16 combine unchanged", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_AGRS_FP8_ASYNC_BRIDGE") == "1":
        if (os.environ.get("TASK3_AGRS_ASYNC_NIGHTLY") != "1"
                or os.environ.get("TASK3_AGRS_FP8_RESEARCH") != "1"):
            raise RuntimeError("FP8 async bridge requires both actual transport overlays")
        import importlib.util
        bridge_path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_fp8_research/fp8_async_bridge.py"
        bridge_spec = importlib.util.spec_from_file_location("task3_agrs_fp8_async_bridge", bridge_path)
        bridge_module = importlib.util.module_from_spec(bridge_spec)
        sys.modules[bridge_spec.name] = bridge_module
        bridge_spec.loader.exec_module(bridge_module)
        bridge_module.install()
        print("[task3-overlay] asynchronous source-local FP8 bridge installed", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_AGRS_GRAPH_OVERLAP") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_graph_overlap_research/graph_overlap.py"
        spec = importlib.util.spec_from_file_location("task3_agrs_graph_overlap", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] Graph AgRs overlap: {state}", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_DBO_PREFILL_PRELOAD") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/prefill_module_warmup/preload.py"
        spec = importlib.util.spec_from_file_location("task3_prefill_module_warmup", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] startup module preload: {state}", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_SM120_VARLEN_INDEXER") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/indexer_research/sm120_varlen_indexer.py"
        spec = importlib.util.spec_from_file_location("task3_sm120_varlen", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()
        print("[task3-overlay] SM120 varlen indexer installed", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_DBO_ALIGN_INPUTS") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/dbo_varlen_research/aligned_inputs.py"
        spec = importlib.util.spec_from_file_location("task3_aligned_ubatch_inputs", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()
        print("[task3-overlay] DBO aligned persistent positions + slot mappings installed", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_DBO_ALIGN_TOKEN_MAPS") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/dbo_token_map_alignment/alignment.py"
        spec = importlib.util.spec_from_file_location("task3_aligned_token_maps", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] DBO aligned token maps: {state}", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_DBO_IMMEDIATE_EXCEPTIONS") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/dbo_exception_visibility/immediate.py"
        spec = importlib.util.spec_from_file_location("task3_dbo_immediate", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()

    if os.environ.get("TASK3_ADAPTIVE_SM120") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/adaptive_sm120/adaptive_sm120.py"
        spec = importlib.util.spec_from_file_location("task3_adaptive_sm120", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install_from_env()

    if os.environ.get("TASK3_DBO_REPORT_ALL_ERRORS") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/agrs_async_v1/dbo_error_details.py"
        spec = importlib.util.spec_from_file_location("task3_dbo_error_details", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()
        print("[task3-overlay] DBO complete error reporting installed", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_SPARSE_ZERO_QUERY_NIGHTLY") == "1":
        if os.environ.get("TASK3_SPARSE_ZERO_QUERY") == "1":
            raise RuntimeError("Do not combine old and nightly sparse zero-query patches")
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/dbo_varlen_research/zero_query_nightly.py"
        spec = importlib.util.spec_from_file_location("task3_sparse_zero_nightly", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        state = module.install()
        print(f"[task3-overlay] nightly zero-query dispatch: {state}", file=sys.stderr, flush=True)

    if os.environ.get("TASK3_SPARSE_ZERO_QUERY") == "1":
        import importlib.util
        path = "/home/zoujiarui/aiinfra/task3/runtime/patches/adaptive_sm120/zero_query_sm120.py"
        spec = importlib.util.spec_from_file_location("task3_sparse_zero_query", path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        module.install()
        print("[task3-overlay] SM120 zero-query dispatch installed", file=sys.stderr, flush=True)

try:
    _install()
except Exception:
    import traceback
    traceback.print_exc()
    raise SystemExit("task3 overlay installation failed")

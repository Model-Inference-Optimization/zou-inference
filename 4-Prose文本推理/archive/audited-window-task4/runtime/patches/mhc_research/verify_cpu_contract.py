# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU source/dispatch/warmup/deferred-load contracts; no vLLM imports."""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace

import mhc_single_pass as overlay


def load_fake_module(source, capability, cuda):
    tree = ast.parse(source)
    nodes = []
    names = {"mhc_fused_post_pre_split_config", "require_fused_post_pre_config", "mhc_fused_post_pre_splits"}
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.startswith("_FUSED_POST_PRE_") for t in node.targets):
            nodes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            nodes.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "MhcFusedTileLangKernel":
            node.bases = []
            node.body = [n for n in node.body if isinstance(n, ast.ClassDef) or
                         (isinstance(n, ast.FunctionDef) and n.name in {"dispatch", "warmup_inputs"})]
            nodes.append(node)
    module = ModuleType(overlay.TARGET)
    module.__dict__.update(
        dataclass=dataclass,
        current_platform=SimpleNamespace(is_cuda=lambda: cuda, has_device_capability=lambda c: capability >= c),
        torch=SimpleNamespace(float32="fp32", bfloat16="bf16"),
        make_tilelang_warmup_tensor=lambda dtype, *shape: SimpleNamespace(dtype=dtype, shape=shape),
    )
    # dataclasses resolves postponed annotations through the defining module.
    previous = sys.modules.get(overlay.TARGET)
    sys.modules[overlay.TARGET] = module
    try:
        syntax = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes], type_ignores=[])
        ast.fix_missing_locations(syntax)
        exec(compile(syntax, "<actual-mhc-source-cpu>", "exec"), module.__dict__)
    finally:
        if previous is None:
            del sys.modules[overlay.TARGET]
        else:
            sys.modules[overlay.TARGET] = previous
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.read_text()
    assert sha256(source.encode()).hexdigest() == overlay.SOURCE_SHA256
    before = set(sys.modules)
    meta_before = list(sys.meta_path)
    assert overlay.install(enabled=False)["state"] == "disabled"
    assert sys.meta_path == meta_before
    checks, changed = 0, 0
    representatives = []
    for capability in [89, 90, 100, 120]:
        for cuda in [False, True]:
            module = load_fake_module(source, capability, cuda)
            original = module.mhc_fused_post_pre_split_config
            dispatch = module.MhcFusedTileLangKernel.dispatch
            overlay._patch_module(module)
            assert module.MhcFusedTileLangKernel.dispatch is dispatch
            current = module.mhc_fused_post_pre_split_config
            kernel = module.MhcFusedTileLangKernel()
            for hidden in [128, 4095, 4096, 4097, 5120, 6144, 7168]:
                for hc in [1, 2, 3, 4, 5]:
                    keys = set()
                    for tokens in [0, 1, 2, 3, 4, 5, 15, 16, 32, 33]:
                        old, new = original(tokens, hidden, hc), current(tokens, hidden, hc)
                        eligible = cuda and capability >= 100 and 1 <= tokens <= 4 and hidden == 4096 and hc == 4
                        assert new == ((2, 16, 256) if eligible else old)
                        checks += 1
                        changed += old != new
                        if tokens > 0 and new is not None:
                            key = kernel.dispatch(num_tokens=tokens, hidden_size=hidden, hc_mult=hc)
                            assert (key.tile_n, key.n_splits, key.n_thr) == new
                            keys.add(key)
                    for key in keys:
                        inputs = kernel.warmup_inputs(key)
                        count = inputs["residual_in"].shape[0]
                        assert kernel.dispatch(num_tokens=count, hidden_size=hidden, hc_mult=hc) == key
                        assert inputs["x_in"].shape == (count, hidden)
                        assert inputs["weight_t"].shape == (hc * (hc + 2), hc, hidden)
                        if capability == 120 and cuda and hidden == 4096 and hc == 4:
                            representatives.append({"config": [key.tile_n, key.n_splits, key.n_thr], "tokens": count})
            assert current(33, 4096, 4) is None
            try:
                module.require_fused_post_pre_config(33, 4096, 4)
            except ValueError:
                pass
            else:
                raise AssertionError("out-of-range fused config did not fail")

    # Real deferred Loader runs the underlying module before replacing symbols;
    # source mismatch must fail before the original loader executes.
    loaded = []
    class FakeLoader:
        def create_module(self, spec):
            return None
        def exec_module(self, module):
            loaded.append(module)
    valid = load_fake_module(source, 120, True)
    loader = overlay._LazyLoader(FakeLoader(), args.source)
    assert loader.create_module(None) is None
    loader.exec_module(valid)
    assert len(loaded) == 1 and valid.mhc_fused_post_pre_split_config(1, 4096, 4) == (2, 16, 256)
    with tempfile.TemporaryDirectory(prefix="task3-mhc-hash-") as directory:
        bad = Path(directory) / "changed.py"
        bad.write_text(source + "\n# changed\n")
        try:
            overlay._LazyLoader(FakeLoader(), bad).exec_module(load_fake_module(source, 120, True))
        except RuntimeError:
            pass
        else:
            raise AssertionError("source mismatch accepted")
    assert len(loaded) == 1

    try:
        assert overlay.install(enabled=True)["state"] == "pending_import"
        assert overlay.install(enabled=True)["state"] == "pending_import"
        assert sys.meta_path.count(overlay._finder) == 1
        assert overlay._finder.find_spec("unrelated.module") is None
    finally:
        sys.meta_path[:] = meta_before
        overlay._finder = None
    sys.modules[overlay.TARGET] = load_fake_module(source, 120, True)
    try:
        try:
            overlay.install(enabled=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError("late patch accepted")
    finally:
        del sys.modules[overlay.TARGET]
    assert not any(n == "torch" or n.startswith("torch.") or n == "vllm" or n.startswith("vllm.") for n in set(sys.modules) - before)
    print(json.dumps({"status": "PASS", "configuration_cases": checks,
                      "changed_cases": changed, "warmup_representatives": sorted(representatives, key=lambda r: r["tokens"]),
                      "dispatch_unchanged": True, "source_guard": True, "deferred_loader": True,
                      "torch_or_vllm_imported": False, "gpu_validation": "NOT_RUN"}, indent=2))


if __name__ == "__main__":
    main()

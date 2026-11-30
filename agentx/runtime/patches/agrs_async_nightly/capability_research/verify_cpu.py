"""CPU-only tests for the task3 AgRs/DBO/source-FP8 capability gate."""
from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CAPABILITY_PATH = HERE / "capability.py"
if not CAPABILITY_PATH.is_file():
    CAPABILITY_PATH = HERE / "task3_agrs_dbo_fp8_capability.py"
spec = importlib.util.spec_from_file_location(
    "task3_agrs_dbo_fp8_capability", CAPABILITY_PATH
)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def check_rejects(kwargs, expected):
    try:
        module.validate_contract(**kwargs)
    except expected:
        return
    raise AssertionError(f"expected {expected.__name__}")


base = dict(
    overlay_installed=True,
    fp8_entry_installed=True,
    fp8_experts_registered=True,
    nightly_prepare_active=True,
    nightly_finalize_active=True,
    dbo_enabled=False,
    graph_mode="FULL_AND_PIECEWISE",
)
cap = module.validate_contract(**base)
assert cap.async_prepare_finalize and cap.fp8_dispatch and cap.bf16_combine
assert cap.graph_mode == "FULL_AND_PIECEWISE"

dbo_full = {**base, "dbo_enabled": True, "graph_mode": "FULL"}
assert module.validate_contract(**dbo_full).dbo
dbo_eager = {**base, "dbo_enabled": True, "graph_mode": "NONE"}
assert module.validate_contract(**dbo_eager).dbo

check_rejects({**base, "overlay_installed": False}, RuntimeError)
check_rejects({**base, "fp8_experts_registered": False}, RuntimeError)
check_rejects({**base, "nightly_finalize_active": False}, RuntimeError)
check_rejects(dbo_full | {"graph_mode": "FULL_AND_PIECEWISE"}, RuntimeError)
check_rejects(base | {"graph_mode": "DECODER_ONLY"}, ValueError)

for path in (CAPABILITY_PATH, Path(__file__)):
    ast.parse(path.read_text(), filename=str(path))
assert "torch" not in __import__("sys").modules
print("task3 AgRs/DBO/source-FP8 capability CPU contract passed")

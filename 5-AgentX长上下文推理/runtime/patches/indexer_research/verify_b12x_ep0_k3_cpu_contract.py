"""Standard-library shape and routing checks; no torch, vLLM, or CUDA."""
from __future__ import annotations

import copy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS

root = Path(__file__).parent
path = root / "sm120_varlen_b12x_ep0_k3.py"
spec = importlib.util.spec_from_file_location("task3_b12x_k3_candidate", path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
assert "torch" not in sys.modules and "vllm" not in sys.modules

config = NS(
    model_config=NS(
        hf_config=NS(
            architectures=["DeepseekV4ForCausalLM"],
            index_head_dim=128,
            index_n_heads=64,
            index_topk=512,
        )
    ),
    parallel_config=NS(
        tensor_parallel_size=1,
        data_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    ),
    attention_config=NS(indexer_kv_dtype="fp8"),
    speculative_config=NS(
        method="dspark",
        num_speculative_tokens=3,
        enable_adaptive_verification=False,
    ),
)
assert candidate.eligible_config(config)
for parent, key, value in [
    ("parallel_config", "enable_expert_parallel", True),
    ("parallel_config", "data_parallel_size", 1),
    ("parallel_config", "tensor_parallel_size", 4),
    ("speculative_config", "num_speculative_tokens", 5),
    ("attention_config", "indexer_kv_dtype", "fp4"),
]:
    other = copy.deepcopy(config)
    setattr(getattr(other, parent), key, value)
    assert not candidate.eligible_config(other), (parent, key, value)

uniform = candidate.plan_k3_rows([4, 4], [132096, 131072], padded_rows=8)
assert uniform["route"] == "sm120_varlen_next_n1"
assert uniform["real_rows"] == 8
assert [a["width"] for a in uniform["atoms"]] == [2, 2, 2, 2]
assert [a["owner"] for a in uniform["atoms"]] == [0, 0, 1, 1]

ragged = candidate.plan_k3_rows(
    [0, 1, 3, 4, 2],
    [0, 129, 257, 513, 263],
    padded_rows=16,
)
assert ragged["real_rows"] == 10
assert [a["width"] for a in ragged["atoms"][:5]] == [1, 2, 1, 2, 2]
assert all(
    ragged["rows"][a["start"]]["owner"]
    == ragged["rows"][a["start"] + a["width"] - 1]["owner"]
    for a in ragged["atoms"]
)
assert all(r["context_len"] == 0 for r in ragged["rows"][10:])
assert len({r["owner"] for r in ragged["rows"][10:]}) == 6
assert ragged["topk_row_ends"][:10] == [
    r["context_len"] for r in ragged["rows"][:10]
]

empty = candidate.plan_k3_rows([0, 0, 0], [0, 0, 0])
assert empty["route"] == "zero_query_dummy"
assert empty["real_rows"] == 0
assert empty["rows"] == [{"owner": 3, "context_len": 0, "padding": True}]
assert empty["atoms"] == [
    {"start": 0, "width": 1, "owner": 3, "kernel_context_len": 0}
]
assert empty["topk_row_ends"] == [0]

shape = candidate.zero_query_shape(num_decode_reqs=3, block_table_width=12)
assert shape["actual_decode_tokens"] == 0
assert shape["q_shape"] == (1, 1, 64, 128)
assert shape["seq_lens_shape"] == (1, 1) and shape["seq_lens"] == [[0]]
assert shape["block_table_shape"] == (1, 12)
assert shape["decode_lens"] == [1] and shape["indices"] == [3]
assert shape["topk_row_ends"] == [0] and not shape["kernel_has_kv_work"]

fixture = "class Builder:\n" + candidate.SOURCE_BEFORE + "                body()\n"
patched = candidate.patch_indexer_source(fixture, verify_base_hash=False)
assert candidate.ZERO_QUERY_PATCH_MARKER in patched
assert "elif self.supports_varlen:" in patched
assert candidate.patch_indexer_source(patched, verify_base_hash=False) == patched
try:
    candidate.patch_indexer_source(fixture + fixture, verify_base_hash=False)
except RuntimeError:
    pass
else:
    raise AssertionError("ambiguous source patch must fail closed")

assert "torch" not in sys.modules and "vllm" not in sys.modules
print(
    {
        "passed": True,
        "config_cases": 6,
        "K3_rows": uniform["real_rows"],
        "K3_uniform_atoms": len(uniform["atoms"]),
        "ragged_rows": ragged["real_rows"],
        "ragged_atoms": len(ragged["atoms"]),
        "zero_query_route": empty["route"],
        "GPU_or_model_validation": False,
    }
)

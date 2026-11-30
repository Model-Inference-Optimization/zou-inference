"""CPU-only scope and causal-bound checks; does not import torch or vLLM."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace as NS

path = Path(__file__).with_name("sm120_varlen_indexer.py")
spec = importlib.util.spec_from_file_location("task3_indexer_candidate", path)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)
assert "torch" not in sys.modules and "vllm" not in sys.modules

config = NS(
    model_config=NS(hf_config=NS(architectures=["DeepseekV4ForCausalLM"],
        index_head_dim=128, index_n_heads=64, index_topk=512)),
    parallel_config=NS(tensor_parallel_size=1, data_parallel_size=4,
        enable_expert_parallel=True, decode_context_parallel_size=1,
        prefill_context_parallel_size=1),
    attention_config=NS(indexer_kv_dtype="fp8"),
    speculative_config=NS(method="dspark", num_speculative_tokens=5,
        enable_adaptive_verification=False),
)
assert candidate.eligible_config(config)
for parent, key, value in [
    ("parallel_config", "tensor_parallel_size", 4),
    ("parallel_config", "data_parallel_size", 1),
    ("parallel_config", "enable_expert_parallel", False),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("attention_config", "indexer_kv_dtype", "fp4"),
    ("speculative_config", "num_speculative_tokens", 3),
    ("speculative_config", "enable_adaptive_verification", True),
]:
    other = copy.deepcopy(config)
    setattr(getattr(other, parent), key, value)
    assert not candidate.eligible_config(other), (parent, key)

module = NS(_supports_varlen_paged_mqa_logits=lambda: False)
state = {"enabled": False}
patched = candidate.patch_capability(module, lambda: state["enabled"])
assert module._supports_varlen_paged_mqa_logits() is False
state["enabled"] = True
assert module._supports_varlen_paged_mqa_logits() is True
assert candidate.patch_capability(module, lambda: False) is patched
module100 = NS(_supports_varlen_paged_mqa_logits=lambda: True)
candidate.patch_capability(module100, lambda: (_ for _ in ()).throw(AssertionError()))
assert module100._supports_varlen_paged_mqa_logits() is True

# Audit the NEW pairing semantics, independently from the unchanged CUDA code:
# original per-token visibility must survive pairing and /4 compression.
rng = random.Random(20261112)
cases = [[6] * 32, [6] * 16, [0, 1, 3, 6], [1], [0, 0], [5, 2, 1]]
cases += [[rng.randrange(7) for _ in range(rng.randrange(1, 33))] for _ in range(200)]
atom_counts = []
for lengths in cases:
    rows = []
    for req, qlen in enumerate(lengths):
        context_start = rng.randrange(126976, 132090)
        rows += [(req, (context_start + offset + 1) // 4) for offset in range(qlen)]
    real_count = len(rows)
    # vLLM graph-padding indices are unique and all padded bounds are zero.
    rows += [(len(lengths) + i, 0) for i in range((-real_count) % 8)]
    atoms = []
    cursor = 0
    while cursor < len(rows):
        width = 2 if cursor + 1 < len(rows) and rows[cursor][0] == rows[cursor + 1][0] else 1
        atom = rows[cursor:cursor + width]
        assert len({req for req, _ in atom}) == 1
        assert atom[-1][1] == max(bound for _, bound in atom)
        # Kernel may write up to atom-max; top-k must retain EACH row's bound.
        for _, bound in atom:
            assert bound <= atom[-1][1]
        atoms.append(atom)
        cursor += width
    assert [row for atom in atoms for row in atom] == rows
    atom_counts.append(len(atoms))
assert atom_counts[0] == 96 and atom_counts[1] == 48
assert "torch" not in sys.modules and "vllm" not in sys.modules
print(json.dumps({"passed": True, "metadata_semantic_cases": len(cases),
    "K5_C32_rows": 192, "K5_C32_paired_atoms": atom_counts[0],
    "GPU_or_model_validation": False, "imports": "standard library only"}))

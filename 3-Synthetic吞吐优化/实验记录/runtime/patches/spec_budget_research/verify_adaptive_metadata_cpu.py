"""CPU-only contracts for the real nightly adaptive metadata path.

Executes source-extracted native compact/split functions and a NumPy emulator of
the exact Triton metadata-kernel AST. This is not GPU numerical validation.
"""
from __future__ import annotations
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import numpy as np
import sm120_adaptive_varlen as profile


ROOT = Path(__file__).resolve().parents[2] / "venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"


def extract_function(relative, name, namespace, class_name=None):
    tree = ast.parse((ROOT / relative).read_text())
    scope = tree.body
    if class_name:
        scope = next(n for n in scope if isinstance(n, ast.ClassDef) and n.name == class_name).body
    fn = copy.deepcopy(next(n for n in scope if isinstance(n, ast.FunctionDef) and n.name == name))
    fn.decorator_list = []
    fn.returns = None
    for arg in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]:
        arg.annotation = None
    if fn.args.vararg: fn.args.vararg.annotation = None
    if fn.args.kwarg: fn.args.kwarg.annotation = None
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, str(ROOT / relative) + ":cpu-contract", "exec"), namespace)
    return namespace[name]


class Tensor(np.ndarray):
    def to(self, dtype):
        return tensor(self.astype(dtype))
    def int(self):
        return self.to(np.int32)
    def argmax(self, axis=None, out=None, *, dim=None):
        return tensor(np.asarray(self).argmax(axis=dim if dim is not None else axis, out=out))


def tensor(value):
    return np.asarray(value).view(Tensor)


class Ptr:
    def __init__(self, data, offset=0):
        self.data = np.asarray(data).reshape(-1)
        self.offset = np.asarray(offset)
    def __add__(self, value):
        return Ptr(self.data, self.offset + np.asarray(value))
    __radd__ = __add__


class TL:
    int32 = np.int32
    int64 = np.int64
    program = 0
    @staticmethod
    def full(shape, value, dtype):
        return tensor(np.full(shape, value, dtype=dtype))
    @staticmethod
    def arange(start, stop):
        return tensor(np.arange(start, stop, dtype=np.int32))
    @staticmethod
    def sum(value, axis):
        return tensor(np.sum(value, axis=axis))
    @staticmethod
    def where(mask, left, right):
        return tensor(np.where(mask, left, right))
    @staticmethod
    def minimum(left, right):
        return tensor(np.minimum(left, right))
    @classmethod
    def program_id(cls, axis):
        assert axis == 0
        return tensor(np.int32(cls.program))
    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets = np.asarray(pointer.offset, dtype=np.int64)
        mask = np.broadcast_to(mask, offsets.shape)
        values = np.full(offsets.shape, other, dtype=pointer.data.dtype)
        selected = offsets[mask]
        assert np.all((selected >= 0) & (selected < len(pointer.data))), selected
        values[mask] = pointer.data[selected]
        return tensor(values)
    @staticmethod
    def store(pointer, value, mask=True):
        offsets = np.asarray(pointer.offset, dtype=np.int64)
        mask = np.broadcast_to(mask, offsets.shape)
        selected = offsets[mask]
        assert np.all((selected >= 0) & (selected < len(pointer.data))), selected
        values = np.broadcast_to(value, offsets.shape)
        pointer.data[selected] = values[mask]


def config(ep=False):
    return NS(
        model_config=NS(hf_config=NS(architectures=["DeepseekV4ForCausalLM"],
                                    index_head_dim=128, index_n_heads=64, index_topk=512)),
        parallel_config=NS(tensor_parallel_size=1, data_parallel_size=4,
                           pipeline_parallel_size=1, enable_expert_parallel=ep,
                           all2all_backend="allgather_reducescatter",
                           enable_dbo=False, enable_eplb=False,
                           decode_context_parallel_size=1, prefill_context_parallel_size=1),
        attention_config=NS(indexer_kv_dtype="fp8"),
        kernel_config=NS(moe_backend="b12x"),
        speculative_config=NS(method="dspark", num_speculative_tokens=3,
                              enable_adaptive_verification=True),
        lora_config=None,
    )


def check_configuration():
    for ep in (False, True):
        cfg = config(ep)
        original = copy.deepcopy(cfg)
        assert profile.eligible_config(cfg)
        assert cfg == original
        resolved = copy.deepcopy(cfg)
        resolved.attention_config = NS(resolve_indexer_kv_dtype=lambda default: default)
        assert profile.eligible_config(resolved)
        for rank in range(4):
            groups = profile.validate_runtime_groups(
                NS(world_size=1), NS(world_size=4, rank_in_group=rank),
                NS(world_size=4, rank_in_group=rank) if ep else None, ep_enabled=ep)
            assert groups["dp_rank"] == rank
    rejects = [
        ("parallel_config", "tensor_parallel_size", 4),
        ("parallel_config", "data_parallel_size", 2),
        ("parallel_config", "pipeline_parallel_size", 2),
        ("parallel_config", "enable_dbo", True),
        ("parallel_config", "enable_eplb", True),
        ("parallel_config", "enable_expert_parallel", None),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("speculative_config", "enable_adaptive_verification", False),
        ("speculative_config", "num_speculative_tokens", 5),
        ("speculative_config", "method", "mtp"),
        ("speculative_config", "prefill_context_kv_only", True),
        ("attention_config", "indexer_kv_dtype", "mxfp4"),
        ("kernel_config", "moe_backend", "cutlass"),
    ]
    for parent, key, value in rejects:
        cfg = config()
        setattr(getattr(cfg, parent), key, value)
        assert not profile.eligible_config(cfg), (parent, key, value)
    cfg = config(True)
    cfg.parallel_config.all2all_backend = "deepep_high_throughput"
    assert not profile.eligible_config(cfg)
    cfg = config()
    cfg.lora_config = NS()
    assert not profile.eligible_config(cfg)
    assert not profile.eligible_config(NS())
    for kwargs in [
        dict(tp=NS(world_size=2), dp=NS(world_size=4, rank_in_group=0), ep_enabled=False),
        dict(tp=NS(world_size=1), dp=NS(world_size=2, rank_in_group=0), ep_enabled=False),
        dict(tp=NS(world_size=1), dp=NS(world_size=4, rank_in_group=0),
             ep=NS(world_size=4, rank_in_group=1), ep_enabled=True),
    ]:
        try:
            profile.validate_runtime_groups(**kwargs)
        except RuntimeError:
            pass
        else:
            raise AssertionError("invalid runtime groups accepted")
    return len(rejects) + 3


def check_real_metadata_kernel():
    namespace = {"tl": TL, "triton": NS(next_power_of_2=lambda n: 1 << (n - 1).bit_length())}
    relative = "v1/attention/ops/metadata.py"
    extract_function(relative, "_token_request", namespace)
    kernel = extract_function(relative, "_indexer_decode_metadata_kernel", namespace)
    cases = [([1, 4, 4, 1], 16), ([0, 1, 3, 4, 2], 16),
             ([4, 0, 1, 0], 8), ([1, 1, 1, 1], 8)]
    for qlens, padded in cases:
        count = len(qlens)
        qsl = np.array([0, *np.cumsum(qlens)], dtype=np.int32)
        ends = np.array([128000 + 100 * rank + q for rank, q in enumerate(qlens)], dtype=np.int32)
        blocks = np.arange(count * 4, dtype=np.int32).reshape(count, 4) + 1000
        originals = [item.copy() for item in (qsl, ends, blocks)]
        capacity = 24
        seq = np.full(capacity, -9, dtype=np.int32)
        table = np.full((capacity, 4), -9, dtype=np.int32)
        dlens = np.full(capacity, -9, dtype=np.int32)
        owners = np.full(capacity, -9, dtype=np.int32)
        per_req = np.full(count, -9, dtype=np.int32)
        grid = max(count, padded + (capacity - padded + 255) // 256)
        for program in range(grid):
            TL.program = program
            kernel(Ptr(qsl), Ptr(ends), Ptr(blocks), Ptr(seq), Ptr(table),
                   Ptr(dlens), Ptr(owners), Ptr(per_req), count, padded, capacity, 4, 4, 4)
        expected_owners = np.repeat(np.arange(count), qlens)
        actual = sum(qlens)
        np.testing.assert_array_equal(owners[:actual], expected_owners)
        expected_seq = np.concatenate([
            np.arange(end - q + 1, end + 1, dtype=np.int32)
            for end, q in zip(ends, qlens)])
        np.testing.assert_array_equal(seq[:actual], expected_seq)
        np.testing.assert_array_equal(table[:actual], blocks[expected_owners])
        np.testing.assert_array_equal(owners[actual:padded], np.arange(count, count + padded - actual))
        assert not seq[actual:].any()
        assert not table[actual:padded].any()
        assert np.all(dlens[:padded] == 1)
        np.testing.assert_array_equal(per_req, qlens)
        for before, after in zip(originals, (qsl, ends, blocks)):
            np.testing.assert_array_equal(before, after)
        # Compression is applied after expansion in the real builder.
        np.testing.assert_array_equal(seq[:actual] // 4, expected_seq // 4)
    return len(cases)


def check_native_compaction_and_split():
    compact = extract_function(
        "v1/worker/gpu/spec_decode/adaptive_verification.py", "compact_batch",
        {"np": np}, "AdaptiveVerificationManager")
    torch_proxy = NS(all=lambda x: tensor(np.all(x)), any=lambda x: tensor(np.any(x)))
    split = extract_function("v1/attention/backends/utils.py",
                             "split_decodes_and_prefills", {"torch": torch_proxy})
    original_drafts = np.array([3, 3, 3, 3, 0], dtype=np.int32)
    original_scheduled = np.array([4, 4, 4, 4, 7], dtype=np.int32)
    logits = np.array([0, 4, 8, 12, 16, 17], dtype=np.int32)
    for budget, device_lens in [
        (6, [1, 4, 4, 1, 7]),
        (0, [1, 1, 1, 1, 7]),
        (12, [4, 4, 4, 4, 7]),
        (1, [1, 1, 1, 2, 7]),
    ]:
        manager = NS(_batch_budget=({}, {}, budget), num_bonus_tokens=1)
        cpu_lens, _ = compact(manager, original_drafts.copy(), original_scheduled.copy(), logits.copy())
        if budget == 6:
            assert list(cpu_lens) == [3, 3, 2, 2, 7]
            assert list(cpu_lens) != device_lens
        cpu_starts = tensor(np.array([0, *np.cumsum(cpu_lens)], dtype=np.int32))
        gpu_starts = np.array([0, *np.cumsum(device_lens)], dtype=np.int32)
        assert int(cpu_starts[4]) == int(gpu_starts[4]) == 4 + budget
        metadata = NS(max_query_len=7, num_reqs=5, num_actual_tokens=sum(device_lens),
                      query_start_loc_cpu=cpu_starts)
        assert split(metadata, decode_threshold=4) == (4, 1, 4 + budget, 7)
        np.testing.assert_array_equal(np.diff(cpu_starts[4:]), np.diff(gpu_starts[4:]))
    return 4


class Buffer:
    def __init__(self, array):
        self.array = np.asarray(array)
    def __getitem__(self, index):
        return Buffer(self.array[index])
    def zero_(self):
        self.array.fill(0)
        return self
    def fill_(self, value):
        self.array.fill(value)
        return self


def check_real_zero_branch(core):
    tree = core.patched_build_ast((ROOT / core.INDEXER).read_text())
    compile(tree, "<actual-adaptive-patched-build>", "exec")
    branch = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                  and ast.unparse(n.test) == "self.supports_varlen and num_decode_tokens == 0")
    builder = NS(
        supports_varlen=True,
        decode_seq_lens_buffer=Buffer(np.full(16, 99)),
        expanded_block_table_buffer=Buffer(np.full((16, 4), 99)),
        decode_lens_buffer=Buffer(np.full(16, 99)),
        decode_indices_buffer=Buffer(np.full(16, 99)),
        per_req_decode_lens_buffer=Buffer(np.full(16, 99)),
    )
    namespace = {"self": builder, "num_decode_tokens": 0, "num_decodes": 3}
    exec(compile(ast.Module(body=[copy.deepcopy(branch)], type_ignores=[]),
                 "<actual-zero-query-branch>", "exec"), namespace)
    assert namespace["seq_lens"].array.tolist() == [0]
    assert namespace["block_table"].array.tolist() == [[0, 0, 0, 0]]
    assert namespace["decode_lens"].array.tolist() == [1]
    assert namespace["decode_indices"].array.tolist() == [3]
    assert builder.per_req_decode_lens_buffer.array[:3].tolist() == [0, 0, 0]
    assert np.all(builder.decode_seq_lens_buffer.array[1:] == 99)
    assert namespace["requires_padding"] is False
    # The wrapper must not redirect non-adaptive or other-model calls.
    call = profile.make_build_wrapper(lambda self: "stock", lambda self: "patched", lambda: True)
    assert call(NS(vllm_config=config())) == "patched"
    other = config()
    other.speculative_config.enable_adaptive_verification = False
    assert call(NS(vllm_config=other)) == "stock"
    assert call(NS(vllm_config=NS())) == "stock"


def main():
    core = profile.load_core()
    hashes = core.verify_sources(ROOT, profile.EXPECTED_SOURCES)
    rejected = check_configuration()
    kernel_cases = check_real_metadata_kernel()
    compact_cases = check_native_compaction_and_split()
    check_real_zero_branch(core)
    boundary = profile.source_boundary_evidence(ROOT, config(True))
    assert "torch" not in sys.modules and "vllm" not in sys.modules
    print(json.dumps({
        "passed": True, "profile": profile.PROFILE,
        "qualified_configurations": ["EP0 TP1 DP4", "EP4 TP1 DP4 AgRs"],
        "config_rejections": rejected, "runtime_group_rejections": 3,
        "actual_native_compact_and_split_cases": compact_cases,
        "actual_triton_metadata_AST_cpu_emulation_cases": kernel_cases,
        "cpu_device_query_distribution_mismatch_tested": True,
        "actual_zero_query_patched_branch_executed": True,
        "actual_build_AST_compiled": True,
        "padding_sentinels_and_read_only_inputs_checked": True,
        "source_files": len(hashes), "source_sha256": hashes,
        "source_boundary": boundary,
        "module_sha256": hashlib.sha256(Path(profile.__file__).read_bytes()).hexdigest(),
        "torch_or_vllm_imported": False,
        "gpu_execution": False, "gpu_correctness_validated": False,
        "performance_validated": False,
    }, indent=2))


if __name__ == "__main__":
    main()

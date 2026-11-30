"""CPU contract tests; execute pinned native prepare plus existing staging."""
from __future__ import annotations

import __future__
import ast
from collections import namedtuple
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import alignment as patch

assert "torch" not in sys.modules and "vllm" not in sys.modules
assert patch._TORCH is None
assert patch.install() == {"installed": False, "reason": "opt-in flag not set"}
IMPORT_INERT = True
HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "dbo_varlen_research"
sys.path.insert(0, str(PREVIOUS))
spec = importlib.util.spec_from_file_location(
    "task3_previous_alignment_contract_helpers", PREVIOUS / "verify_cpu_contract.py"
)
helpers = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = helpers
spec.loader.exec_module(helpers)
ROOT = helpers.ROOT
ALIGNED_SHA256 = "ec22b05dc2529e2dda9d0a7beb7086d38f1d983eb1f70f7536c3e239bfc805f4"


@dataclass
class Compressor:
    token_to_req_indices: object
    block_table: object
    block_size: int = 4


@dataclass(frozen=True)
class Nested:
    children: object
    label: str = "unchanged"


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        import numpy
        cls.torch = torch
        patch._TORCH = torch
        helpers.aligned._TORCH = torch
        cls.ns = helpers.native_functions(torch, numpy)
        assert not torch.cuda.is_initialized()

    def runner(self, lanes=2):
        runner = NS(
            num_ubatches=lanes, device=self.torch.device("cpu"),
            vllm_config=helpers.config(),
        )
        patch.allocate_lane_buffers(runner)
        return runner

    def unaligned(self, values):
        t = self.torch
        raw = t.empty(len(values) + 1, dtype=t.int32)
        view = raw[1:]
        view.copy_(t.tensor(values, dtype=t.int32))
        self.assertNotEqual(view.data_ptr() % 64, 0)
        return view

    def test_import_and_explicit_opt_in(self):
        self.assertTrue(IMPORT_INERT)
        self.assertNotIn("vllm", sys.modules)
        self.assertIsNone(os.environ.get(patch.FLAG))

    def test_pinned_sources_and_unchanged_positions_overlay(self):
        self.assertEqual(sha256((ROOT / patch.SOURCE).read_bytes()).hexdigest(), patch.SOURCE_SHA256)
        self.assertEqual(sha256((PREVIOUS / "aligned_inputs.py").read_bytes()).hexdigest(), ALIGNED_SHA256)
        site = HERE.parents[1] / "sitecustomize.py"
        source = site.read_text()
        ast.parse(source)
        self.assertEqual(source.count('if os.environ.get("TASK3_DBO_ALIGN_TOKEN_MAPS")'), 1)
        self.assertLess(source.index('if os.environ.get("TASK3_DBO_ALIGN_INPUTS")'),
                        source.index('if os.environ.get("TASK3_DBO_ALIGN_TOKEN_MAPS")'))

    def test_alignment_and_lane_isolation_for_arbitrary_lane_count(self):
        runner = self.runner(lanes=4)
        buffers = runner._task3_dbo_aligned_token_maps
        self.assertEqual(patch.capacity_for(helpers.config()), 32)
        self.assertTrue(all(value.data_ptr() % 64 == 0 for value in buffers))
        self.assertEqual(len({value.data_ptr() for value in buffers}), 4)
        self.assertEqual(runner._task3_dbo_token_map_bytes, 4 * 32 * 4)
        first = patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": self.unaligned([0, 0, 1])})
        other = patch.align_metadata_token_maps(runner, 1, {"token_to_req_indices": self.unaligned([2, 2, 3])})
        self.assertEqual(first["token_to_req_indices"].tolist(), [0, 0, 1])
        self.assertEqual(other["token_to_req_indices"].tolist(), [2, 2, 3])

    def test_nested_metadata_aliases_fields_values_and_lengths_preserved(self):
        runner = self.runner()
        source = self.unaligned([0, 0, 0, 1, 1, 2])
        block_table = self.torch.arange(6).reshape(2, 3)
        compressor = Compressor(source, block_table)
        Pair = namedtuple("Pair", "metadata tag")
        original = {
            "first": Nested([compressor, {"token_to_req_indices": source}]),
            "second": (compressor, Pair(compressor, "tag")),
            "none": {"token_to_req_indices": None},
        }
        result = patch.align_metadata_token_maps(runner, 0, original)
        target = result["first"].children[0].token_to_req_indices
        self.assertEqual(target.data_ptr() % 64, 0)
        self.assertEqual(target.tolist(), source.tolist())
        self.assertEqual(target.shape, source.shape)
        self.assertIs(result["first"].children[0], result["second"][0])
        self.assertIs(result["second"][1].metadata, result["second"][0])
        self.assertIs(result["first"].children[1]["token_to_req_indices"], target)
        self.assertIs(result["second"][0].block_table, block_table)
        self.assertEqual(result["first"].label, "unchanged")
        self.assertIs(original["first"].children[0].token_to_req_indices, source)
        self.assertIs(result["none"], original["none"])

    def test_replay_refresh_keeps_stable_pointer(self):
        runner = self.runner()
        first = patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": self.unaligned([0, 0, 1, 1])})
        pointer = first["token_to_req_indices"].data_ptr()
        second = patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": self.unaligned([7, 8])})
        self.assertEqual(second["token_to_req_indices"].data_ptr(), pointer)
        self.assertEqual(second["token_to_req_indices"].tolist(), [7, 8])
        self.assertEqual(second["token_to_req_indices"].numel(), 2)

    def test_distinct_values_and_lengths_are_never_silently_merged(self):
        runner = self.runner()
        source = self.unaligned([0, 0, 1])
        for other in (source[:2], self.unaligned([4, 4, 5])):
            with self.assertRaisesRegex(RuntimeError, "distinct token-map views"):
                patch.align_metadata_token_maps(
                    runner, 0, [Compressor(source, None), {"token_to_req_indices": other}]
                )

    def test_capacity_type_shape_and_lane_errors(self):
        t = self.torch
        runner = self.runner()
        for bad in (t.zeros(3, dtype=t.int64), t.zeros((2, 2), dtype=t.int32), [0, 1]):
            with self.assertRaises(RuntimeError):
                patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": bad})
        with self.assertRaisesRegex(RuntimeError, "exceeds staging capacity"):
            patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": t.zeros(33, dtype=t.int32)})
        with self.assertRaisesRegex(RuntimeError, "outside allocated"):
            patch.align_metadata_token_maps(runner, 2, {"token_to_req_indices": self.unaligned([0])})

    def test_empty_and_missing_maps_preserve_semantics(self):
        runner = self.runner()
        original = Nested([{"token_to_req_indices": None}, {"other": 10}])
        self.assertIs(patch.align_metadata_token_maps(runner, 0, original), original)
        result = patch.align_metadata_token_maps(runner, 0, {"token_to_req_indices": self.torch.empty(0, dtype=self.torch.int32)})
        self.assertEqual(result["token_to_req_indices"].shape, (0,))

    def test_wrapper_preserves_context_and_original_arguments(self):
        runner = self.runner()
        sentinel = object()
        source = self.unaligned([0, 0, 1])
        contexts = [NS(attn_metadata=Compressor(source, sentinel), other=sentinel) for _ in range(2)]
        state = NS(forward_contexts=contexts, slices=sentinel)
        calls = []

        def original(instance, value, *, for_capture=False):
            calls.append((instance, value, for_capture))
            return state

        result = patch.wrap_prepare(original)(runner, sentinel, for_capture=True)
        self.assertIs(result, state)
        self.assertIs(result.slices, sentinel)
        self.assertEqual(calls, [(runner, sentinel, True)])
        self.assertIs(contexts[0].other, sentinel)
        self.assertNotEqual(contexts[0].attn_metadata.token_to_req_indices.data_ptr(),
                            contexts[1].attn_metadata.token_to_req_indices.data_ptr())

    def test_actual_native_prepare_composes_with_positions_and_slots(self):
        t = self.torch
        aligned = helpers.aligned
        ns = dict(self.ns)
        ns.update(
            CUDAGraphMode=NS(FULL="FULL"), UBatchState=lambda **kw: NS(**kw),
            build_slot_mappings_by_layer=lambda slots, kv: {i: row for i, row in enumerate(slots)},
            _task3_dbo_begin_prepare=aligned.begin_prepare,
            _task3_dbo_align_batch=aligned.align_lane_batch,
            _task3_dbo_align_slots=aligned.align_lane_slots,
            _task3_dbo_slice_model_inputs=aligned.slice_aligned_model_inputs,
        )
        tree = aligned.transformed_methods((ROOT / aligned.SOURCE).read_text())
        exec(compile(tree, "<native-prepare-composed-token-map>", "exec",
                     flags=__future__.annotations.compiler_flag), ns)
        calls = []

        def metadata(batch, mode, blocks, slots, groups, kv, **kwargs):
            values = []
            for i, count in enumerate(batch.num_scheduled_tokens):
                values.extend([i] * int(count))
            mapping = self.unaligned(values)
            calls.append((batch, slots, mapping, kwargs))
            item = Compressor(mapping, blocks[0])
            return {"compressor0": item, "compressor1": item}

        runner = NS(
            num_ubatches=2, dcp_size=1, dcp_rank=0, cp_interleave=1,
            vllm_config=helpers.config(), device=t.device("cpu"), attn_groups=[],
            kv_cache_config=NS(kv_cache_groups=[0]),
            model_state=NS(rope_state=None, prepare_attn=metadata),
            ubatch_query_start_loc=[t.empty(8, dtype=t.int32) for _ in range(2)],
            ubatch_seq_lens=[t.empty(8, dtype=t.int32) for _ in range(2)],
            ubatch_dcp_local_seq_lens=[None, None],
            _make_forward_contexts=lambda slices, metadata, slots, padding:
                [NS(attn_metadata=value, slot_mapping=slot) for value, slot in zip(metadata, slots)],
        )
        aligned.allocate_lane_buffers(runner)
        patch.allocate_lane_buffers(runner)
        batch = helpers.make_batch(self.ns, [4, 4, 4])
        blocks = (t.arange(12).reshape(3, 4),)
        slots = t.arange(12, dtype=t.int64).reshape(1, 12)
        result = patch.wrap_prepare(ns["prepare"])(
            runner, batch, blocks, slots, NS(cg_mode="FULL", uniform_token_count=4),
            for_capture=True,
        )
        self.assertEqual([(s.token_slice.start, s.token_slice.stop) for s in result.slices],
                         [(0, 4), (4, 12)])
        self.assertEqual(calls[1][0].query_start_loc.tolist(), [0, 4, 8])
        self.assertEqual(calls[1][0].positions.data_ptr() % 64, 0)
        self.assertEqual(calls[1][1].data_ptr() % 64, 0)
        self.assertTrue(calls[1][3]["for_capture"])
        for i, context in enumerate(result.forward_contexts):
            metadata = context.attn_metadata
            mapping = metadata["compressor0"].token_to_req_indices
            self.assertEqual(mapping.data_ptr() % 64, 0)
            self.assertEqual(mapping.tolist(), calls[i][2].tolist())
            self.assertEqual(mapping.numel(), calls[i][2].numel())
            self.assertIs(metadata["compressor0"], metadata["compressor1"])


if __name__ == "__main__":
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(Contract)
    )
    import torch
    evidence = {
        "passed": result.wasSuccessful(), "tests": result.testsRun,
        "gpu_initialized": torch.cuda.is_initialized(), "import_inert": IMPORT_INERT,
        "native_prepare_and_current_positions_overlay_executed_on_cpu": True,
        "alignment_sha256": sha256(Path(patch.__file__).read_bytes()).hexdigest(),
        "existing_aligned_inputs_sha256": sha256((PREVIOUS / "aligned_inputs.py").read_bytes()).hexdigest(),
        "gpu_full_model_or_throughput_validated": False,
    }
    print(json.dumps(evidence, indent=2))
    if len(sys.argv) > 1:
        with open(sys.argv[1], "x") as output:
            json.dump(evidence, output, indent=2)
            output.write("\n")
    raise SystemExit(0 if result.wasSuccessful() and not torch.cuda.is_initialized() else 1)

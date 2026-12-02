"""Standard-library-only checks of nested DBO output order and structure."""
from __future__ import annotations

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


@dataclass
class Tensor:
    rows: list


class IntermediateTensors:
    def __init__(self, tensors):
        self.tensors = tensors


def cat(values, dim):
    assert dim == 0
    if not all(isinstance(item, Tensor) for item in values):
        raise TypeError("cat expects tensor leaves")
    return Tensor([row for item in values for row in item.rows])


def load(filename):
    name = "task3_merge_cpu_" + filename.removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.module = load("dbo_recursive_merge.py")
        self.module._BINDINGS = SimpleNamespace(
            torch=SimpleNamespace(Tensor=Tensor, cat=cat), IntermediateTensors=IntermediateTensors,
        )

    def test_dspark_nested_aux_keeps_layers_and_token_order(self):
        first = (Tensor(["h0", "h1"]), [Tensor(["L0-t0", "L0-t1"]), Tensor(["L1-t0", "L1-t1"])])
        second = (Tensor(["h2"]), [Tensor(["L0-t2"]), Tensor(["L1-t2"])])
        result = self.module.merge_outputs([first, second])
        self.assertIsInstance(result, tuple)
        self.assertIsInstance(result[1], list)
        self.assertEqual(result[0].rows, ["h0", "h1", "h2"])
        self.assertEqual(result[1][0].rows, ["L0-t0", "L0-t1", "L0-t2"])
        self.assertEqual(result[1][1].rows, ["L1-t0", "L1-t1", "L1-t2"])
        # Demonstrate the exact pre-patch failure with the same input structure.
        with self.assertRaises(TypeError):
            tuple(cat(parts, dim=0) for parts in zip(first, second))

    def test_empty_tail_tensor_and_optional_aux(self):
        result = self.module.merge_outputs([(Tensor([1, 2]), [Tensor([3, 4])], None), (Tensor([]), [Tensor([])], None)])
        self.assertEqual(result, (Tensor([1, 2]), [Tensor([3, 4])], None))

    def test_intermediate_tensors_preserve_named_fields(self):
        result = self.module.merge_outputs([
            IntermediateTensors({"hidden": Tensor([1]), "aux": Tensor([10])}),
            IntermediateTensors({"hidden": Tensor([2]), "aux": Tensor([20])}),
        ])
        self.assertIsInstance(result, IntermediateTensors)
        self.assertEqual(result.tensors, {"hidden": Tensor([1, 2]), "aux": Tensor([10, 20])})

    def test_inconsistent_container_or_layer_count_fails(self):
        cases = [
            [([Tensor([1])],), ([Tensor([2]), Tensor([3])],)],
            [[Tensor([1])], (Tensor([2]),)],
            [Tensor([1]), None],
        ]
        for values in cases:
            with self.assertRaises((ValueError, TypeError)):
                self.module.merge_outputs(values)

    def test_empty_aux_list_preserved_and_inputs_unmodified(self):
        first, second = (Tensor([1]), []), (Tensor([2]), [])
        self.assertEqual(self.module.merge_outputs([first, second]), (Tensor([1, 2]), []))
        self.assertEqual(first, (Tensor([1]), []))

    def test_inert_startup_no_flags_imports_no_runtime(self):
        import os
        names = ("TASK3_AGRS_ASYNC", "TASK3_DBO_RECURSIVE_MERGE", "TASK3_DSPARK_AUX_GUARD")
        saved = {name: os.environ.pop(name, None) for name in names}
        before = set(sys.modules)
        try:
            self.assertEqual(load("startup.py").install_from_env(), {})
            self.assertIsNone(self.module.install_from_env())
            self.assertFalse(any(name == "torch" or name.startswith("vllm") for name in set(sys.modules) - before))
        finally:
            for name, value in saved.items():
                if value is not None:
                    os.environ[name] = value

    def test_dspark_guard_refuses_overwritten_mtp_fallback(self):
        guard = load("dspark_aux_guard.py")
        owner = SimpleNamespace()
        batch = SimpleNamespace(num_tokens=7)
        for aux in (None, []):
            with self.assertRaisesRegex(RuntimeError, "MTP scratch is overwritten"):
                guard._validate_aux(owner, batch, aux)

    def test_dspark_guard_checks_aux_token_coverage(self):
        guard = load("dspark_aux_guard.py")

        class Feature:
            ndim = 2

            def __init__(self, rows, width=4096):
                self.shape = (rows, width)

        guard._TENSOR_TYPE = Feature
        owner, batch = SimpleNamespace(), SimpleNamespace(num_tokens=7)
        with self.assertRaisesRegex(RuntimeError, "at least 7 token rows"):
            guard._validate_aux(owner, batch, [Feature(6)])
        with self.assertRaisesRegex(RuntimeError, "different token counts"):
            guard._validate_aux(owner, batch, [Feature(8), Feature(9)])
        guard._validate_aux(owner, batch, [Feature(8), Feature(8)])
        self.assertEqual(owner._task3_aux_diagnostic_phases, {False})


if __name__ == "__main__":
    unittest.main(verbosity=2)

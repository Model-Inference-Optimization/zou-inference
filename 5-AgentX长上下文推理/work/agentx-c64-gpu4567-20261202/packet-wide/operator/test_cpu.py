"""Source/closure contracts only. Never imports torch/CUDA/vLLM."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("packet_gate_cpu", ROOT / "gate.py")
gate = importlib.util.module_from_spec(spec); spec.loader.exec_module(gate)


class Contracts(unittest.TestCase):
    def test_bounds_do_not_guess_actual_service_rows(self):
        self.assertEqual(gate.sizes_matrix("0,7,31,128"), [(0,7,31,128)])
        for bad in ("0,0,0,0", "1,2,3", "-1,1,2,3", "129,0,0,0"):
            with self.assertRaises(ValueError): gate.sizes_matrix(bad)

    def test_lane_overlap_detection(self):
        self.assertTrue(gate.disjoint((64,32), (96,16)))
        self.assertFalse(gate.disjoint((64,32), (95,16)))
        self.assertTrue(gate.disjoint((0,0), (0,16)))

    def test_three_consumers_clear_fullroute_and_reduce_once(self):
        paths = [ROOT / "reentry_packet/packet_impl.py", ROOT / "reentry_fp8/task3_fp8_impl.py",
                 ROOT / "reentry_fusion/task3_fusion_impl.py"]
        for path in paths:
            tree = ast.parse(path.read_text())
            launch = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_launch_dynamic")
            text = ast.get_source_segment(path.read_text(), launch)
            self.assertEqual(text.count("workspace.route_output.zero_()"), 1)
            self.assertIn("planned_tile_m != 128", text)
            self.assertIn("not deterministic_output", text)
        for path in paths[:2]:
            tree = ast.parse(path.read_text())
            execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "run_prequant")
            self.assertEqual(sum(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "_launch_dynamic_topk_sum" for n in ast.walk(execute)), 1)

    def test_no_accidental_namespace_dependency(self):
        for path in ROOT.rglob("*.py"):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module in ("task3_silu_mapped", "task3_fp8_silu", "task3_fp8_dynamic", "task3_dynamic_mapped"):
                    self.assertEqual(node.level, 1, (path, node.module))
        text = (ROOT / "bootstrap.py").read_text()
        self.assertIn("dynamic.W4A8MaterializedPhase1Kernel = Candidate", text)
        self.assertIn("dict(original.__globals__", text)
        self.assertIn("oracle.__globals__", text)

    def test_threshold_and_transport_failure_retention(self):
        self.assertEqual((gate.MAX_L2, gate.MIN_COSINE), (0.03, 0.999))
        tree = ast.parse((ROOT / "gate.py").read_text())
        attrs = [n.func.attr for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        self.assertIn("all_gatherv", attrs)
        self.assertIn("reduce_scatterv", attrs)
        self.assertIn("save", attrs)
        self.assertNotIn("all_gather_into_tensor", attrs)
        self.assertNotIn("reduce_scatter_tensor", attrs)
        self.assertNotIn("torch", sys.modules)

    def test_exact_fc1_and_fusion_generated_closure(self):
        self.assertEqual(hashlib.sha256((ROOT / "fc1det/phase1_register.py").read_bytes()).hexdigest(),
            "e15802e622bf8f6441c30d74dd140da552f8082acee8022625f7cc68f154184d")
        generation = json.loads((ROOT / "reentry_fusion/generation.json").read_text())
        for relative, expected in generation["output_sha256"].items():
            self.assertEqual(hashlib.sha256((ROOT / "reentry_fusion" / relative).read_bytes()).hexdigest(), expected)


if __name__ == "__main__": unittest.main()

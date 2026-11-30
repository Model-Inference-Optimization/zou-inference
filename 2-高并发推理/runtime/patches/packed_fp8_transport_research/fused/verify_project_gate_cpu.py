"""CPU-only verification of exact controls, project limits and evidence retention."""
from __future__ import annotations
import ast, hashlib, json, math, subprocess, sys, unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from packed_fp8_transport_research.fused import project_gate_contracts as contracts
from packed_fp8_transport_research.fused import gpu_chain_project_gate as gate
from packed_fp8_transport_research.fused.packet_layout import PacketLayout, validate_views

def retained_hashes():
    names = ["chain_contracts.py", "gpu_chain_gate.py", "gpu_chain_repeat_diagnostic.py",
             "gpu-producer-20261113T0725.json", "checkpoint-20261113T0737.json"]
    paths = [HERE / n for n in names]
    paths += list((HERE / "gpu-chain-20261113T0730").glob("*"))
    paths += list((HERE / "gpu-repeat-20261113T0735").glob("*"))
    return {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in paths if p.is_file()}

RETAINED = retained_hashes()

class CPUContracts(unittest.TestCase):
    def test_fixed_project_limits_and_exact_boundary(self):
        self.assertEqual(contracts.PROJECT_LIMITS, {"relative_l2_max": .03, "cosine_min": .999})
        contracts.assert_project_metrics({"finite": True, "relative_l2": .03, "cosine": .999})
        for result in ({"finite": True, "relative_l2": .030001, "cosine": 1.},
                       {"finite": True, "relative_l2": 0., "cosine": .998999},
                       {"finite": False, "relative_l2": 0., "cosine": 1.},
                       {"finite": True, "relative_l2": math.nan, "cosine": 1.}):
            with self.assertRaises(AssertionError): contracts.assert_project_metrics(result)
        self.assertEqual(contracts.LEGACY_LIMITS, {"relative_l2": .002, "cosine": .999998, "relative_max": .02})

    def test_route_recipe_unique_ids_changed_owner_and_slot(self):
        for rank in range(4):
            for lane in (0, 1):
                for rows in (0, 1, 32, 64, 128):
                    ids, weights, owners = contracts.one_active_recipe(rows, rank, 5000, lane)
                    self.assertEqual(len(ids), rows)
                    for row in range(rows):
                        self.assertEqual(len(set(ids[row])), 6)
                        self.assertEqual(sum(weights[row]), 1.)
                        active = weights[row].index(1.)
                        self.assertEqual(owners[row], ids[row][active] % 4)
                    changed = contracts.one_active_recipe(rows, rank, 5137, lane)
                    if rows:
                        self.assertNotEqual(ids, changed[0])
                        self.assertNotEqual(weights, changed[1])
                    if rows >= 32: self.assertEqual(set(owners), {0, 1, 2, 3})

    def test_packet_byte_accounting(self):
        for width, expected in ((4, 4288), (8, 4304)):
            layout = PacketLayout.make(4096, 6, width)
            report = contracts.byte_accounting(layout)
            self.assertEqual(report["packet_bytes_per_row"], expected)
            self.assertEqual(report["padding_bytes_per_row"], 16 if width == 4 else 8)
            self.assertEqual(sum(b-a for a,b in contracts.padding_ranges(layout)), report["padding_bytes_per_row"])
            self.assertFalse(report["physical_NCCL_kernel_reduction_claimed"])

    def test_complete_coverage_rejects_duplicates_missing_and_rank_error(self):
        good = [[{"case_key": "a", "rank": r, "checks_passed": True}] for r in range(4)]
        self.assertTrue(contracts.validate_complete(good, ["a"]))
        for bad in (good[:3], [[], *good[1:]], [[*good[0], *good[0]], *good[1:]]):
            with self.assertRaises(AssertionError): contracts.validate_complete(bad, ["a"])

    def test_cpu_shape_entry_imports_no_torch(self):
        done = subprocess.run([sys.executable, str(HERE / "gpu_chain_project_gate.py"), "--cpu-check"],
                              text=True, capture_output=True, check=True)
        report = json.loads(done.stdout)
        self.assertFalse(report["GPU_executed"])
        self.assertFalse(report["GPU_operator_qualified"])

class CPUTensors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.t = torch
        assert not torch.cuda.is_initialized()
        torch.set_num_threads(1)

    def test_project_numerics_noise_and_large_error(self):
        t = self.t
        a = t.linspace(-1., 1., 4096).reshape(1,-1)
        b = a + .003 * t.sin(t.arange(4096).float()).reshape(1,-1)
        row = contracts.numerical(t, a, b)
        self.assertGreater(row["relative_l2"], .002)
        self.assertLess(row["relative_l2"], .03)
        self.assertFalse(row["legacy_strict_pass"])
        with self.assertRaises(AssertionError): contracts.numerical(t, a, a * 1.05)
        with self.assertRaises(AssertionError): contracts.numerical(t, a, a * math.nan)
        self.assertEqual(contracts.numerical(t, t.zeros(0,4096), t.zeros(0,4096))["cosine"], 1.)
        self.assertEqual(contracts.numerical(t, t.zeros(1,4096), t.zeros(1,4096))["cosine"], 1.)

    def fixture(self, packet=False):
        t = self.t
        layout = PacketLayout.make(4096,6,4)
        fields, partial = [], []
        packets = []
        for lane in (0,1):
            ids, weights, owners = contracts.one_active_recipe(8,0,5000,lane)
            raw = t.zeros((8,layout.row_bytes),dtype=t.uint8)
            q,s,w,i = layout.views(raw)
            q.copy_(t.arange(4096,dtype=t.int64).to(t.uint8).expand(8,-1))
            s.fill_(128)
            w.copy_(t.tensor(weights));i.copy_(t.tensor(ids,dtype=t.int32))
            fields.append((q,s,w,i));packets.append(raw)
            value=t.zeros(8,4096,dtype=t.bfloat16)
            value[t.tensor(owners)==0] = 1
            partial.append(value)
        result={"fields": fields,"partial":partial,
                "output":[v.clone() for v in partial],
                "partial_ptrs":[v.data_ptr() for v in partial],
                "packet_ptrs":[v.data_ptr() for v in packets] if packet else None,
                "workspace_ptrs":[{},{}],"packets":packets if packet else None}
        expected=[tuple(v.clone() for v in lane) for lane in fields]
        return layout,result,expected

    def take_snapshot(self,layout,result,expected):
        with mock.patch.object(self.t.cuda,"synchronize",return_value=None):
            with mock.patch.object(gate,"validate_views",
                   side_effect=lambda *args,**kwargs: validate_views(*args,require_cuda=False)):
                return gate.snapshot(self.t,result,layout,expected,0,"one_active")

    def test_snapshot_owns_data_and_exact_routing(self):
        t=self.t
        layout,result,expected=self.fixture()
        saved=self.take_snapshot(layout,result,expected)
        old=saved["partial"][0].clone()
        result["partial"][0].fill_(9)
        self.assertTrue(t.equal(saved["partial"][0],old))
        result["fields"][0][2][0,0] += .25
        with self.assertRaises(AssertionError):self.take_snapshot(layout,result,expected)

    def test_nonowner_zero_and_padding_corruption_are_rejected(self):
        layout,result,expected=self.fixture(packet=True)
        self.take_snapshot(layout,result,expected)
        gap=contracts.padding_ranges(layout)[0][0]
        result["packets"][0][0,gap]=9
        with self.assertRaises(AssertionError):self.take_snapshot(layout,result,expected)
        result["packets"][0][0,gap]=0
        _,_,owners=contracts.one_active_recipe(8,0,5000,0)
        result["partial"][0][next(i for i,v in enumerate(owners) if v!=0),0]=1
        with self.assertRaises(AssertionError):self.take_snapshot(layout,result,expected)

    def test_native_int64_graph_conversion_retains_original_bytes(self):
        t = self.t
        layout, result, expected = self.fixture()
        result["fields"] = [(*row[:3], row[3].to(t.int64)) for row in result["fields"]]
        expected = [tuple(v.clone() for v in row) for row in result["fields"]]
        result["native_normalized_ids"] = [row[3].to(t.int32) for row in result["fields"]]
        saved = self.take_snapshot(layout, result, expected)
        self.assertEqual(saved["fields"][0][3].dtype, t.int64)
        self.assertEqual(saved["native_normalized_ids"][0].dtype, t.int32)
        # Overflow must fail even when raw field transport itself is exact.
        result["fields"][0][3][0, 0] += 2**32
        expected[0][3][0, 0] += 2**32
        with self.assertRaises(AssertionError): self.take_snapshot(layout, result, expected)

    def test_self_and_all_cross_pairs_are_checked(self):
        layout,result,expected=self.fixture()
        snapshot=self.take_snapshot(layout,result,expected)
        report=gate.compare_repeats(self.t,{"contiguous":[snapshot]*3,"fused":[snapshot]*3})
        kinds=[v["kind"] for v in report["comparisons"]]
        self.assertEqual(kinds.count("native_self"),3)
        self.assertEqual(kinds.count("candidate_self"),3)
        self.assertEqual(kinds.count("cross_path"),9)
        self.assertTrue(report["noise_review_required"])

if __name__ == "__main__":
    for name in ("project_gate_contracts.py","gpu_chain_project_gate.py","verify_project_gate_cpu.py"):
        ast.parse((HERE/name).read_text())
    suite=unittest.TestSuite()
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CPUContracts))
    suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(CPUTensors))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    import torch
    unchanged=retained_hashes()==RETAINED
    record={"passed":result.wasSuccessful() and unchanged and not torch.cuda.is_initialized(),
            "tests":result.testsRun,"cuda_initialized":torch.cuda.is_initialized(),
            "old_gate_and_failures_unchanged":unchanged,"retained_evidence_sha256":RETAINED,
            "GPU_operator_qualified":False,"full_model_qualified":False}
    path=HERE/("project-gate-cpu-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")+".json")
    with path.open("x") as f:json.dump(record,f,indent=2)
    print(json.dumps({"evidence":str(path),**record}))
    raise SystemExit(0 if record["passed"] else 1)

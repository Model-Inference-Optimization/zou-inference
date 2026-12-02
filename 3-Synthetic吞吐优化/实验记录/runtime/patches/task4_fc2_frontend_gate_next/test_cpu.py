"""Meaningful CPU tests for future real-front FC2 gate; imports no CUDA stack."""
from __future__ import annotations
import ast, copy, importlib.util, json, os, pathlib, subprocess, sys, tempfile, types, unittest
from unittest import mock
import contract as c
import gate
import worker

class GeometryAndNumerics(unittest.TestCase):
    def test_exact_geometry_and_all_case_axes(self):
        self.assertEqual(c.GEOMETRY,dict(global_E=256,local_E=64,H=4096,I=2048,topk=6))
        rows=c.case_matrix()
        self.assertEqual(len(rows),6*2*7*2)
        self.assertEqual({row["rows"] for row in rows},{128,257,512,1137,4288,8576})
        self.assertEqual({row["id_bytes"] for row in rows},{4,8})
        self.assertEqual(len({gate.case_key(row) for row in rows}),len(rows))
    def test_wrong_geometry_rejected(self):
        with self.assertRaises(ValueError):c.validate_geometry(c.GEOMETRY|{"local_E":8})
    def test_ownership_maps_keep_exact_local_permutation(self):
        for kind in c.OWNERSHIP:
            for generation in range(5):
                mapping,owned=c.ownership_map(kind,generation)
                self.assertEqual(len(mapping),256)
                self.assertEqual(len(set(owned)),64)
                self.assertEqual(sorted(value for value in mapping if value>=0),list(range(64)))
        self.assertNotEqual(c.ownership_map("identity")[0],c.ownership_map("permuted")[0])
    def test_existing_thresholds_accept_identical_and_reject_changed(self):
        self.assertTrue(c.compare_metrics([1,2,3],[1,2,3])["passed"])
        self.assertFalse(c.compare_metrics([1,0],[1,.1])["passed"])
        self.assertFalse(c.compare_metrics([1,2],[float("nan"),2])["passed"])
        self.assertTrue(c.compare_metrics([0,0],[0,0])["passed"])
    def test_analytic_zero_matrix_exactly_pinned(self):
        self.assertEqual(c.EXACT_ZERO,{"nonlocal_only","invalid_global","zero_input","zero_route"})
        self.assertEqual(c.TOLERANCES,dict(relative_l2_max=.03,cosine_min=.999,finite=True))

class SourceAndProcessIsolation(unittest.TestCase):
    def test_full_source_manifest_validates_without_importing_torch(self):
        self.assertTrue(c.validate_source_manifest()["sources"])
        self.assertNotIn("torch",sys.modules)
        self.assertNotIn("cutlass",sys.modules)
    def test_source_hash_mismatch_rejected(self):
        manifest=copy.deepcopy(c.read(c.SOURCE_MANIFEST))
        first=next(iter(manifest["sources"]))
        manifest["sources"][first]="0"*64
        with self.assertRaisesRegex(RuntimeError,"drift"):c.validate_source_manifest(manifest)
    def test_fresh_independent_arm_commands(self):
        commands=[c.arm_command("python",pathlib.Path("/fixture"),origin,arm,1234)
                  for origin in c.ORIGINS for arm in ("current","next")]
        outputs=[cmd[cmd.index("--output")+1] for cmd in commands]
        self.assertEqual(len(set(outputs)),4)
        self.assertTrue(all("--execute" in cmd and cmd[cmd.index("--parent-pid")+1]=="1234" for cmd in commands))
    def test_invalid_arm_cannot_run(self):
        with self.assertRaises(ValueError):c.arm_command("python","/fixture","mapped_bf16","combined",1234)
    def test_plan_runs_under_import_hook_forbidding_gpu_modules(self):
        source=("import sys,json;sys.path.insert(0,"+repr(str(c.PACKAGE))+");"
            "exec('def audit(event,args):\\n"
            " if event==\"import\" and args[0].split(\".\")[0] in {\"torch\",\"cuda\",\"cutlass\",\"triton\"}:"
            " raise RuntimeError(\"GPU import forbidden\")\\n');"
            "sys.addaudithook(audit);import gate;gate.main([])")
        result=subprocess.run([sys.executable,"-B","-c",source],capture_output=True,text=True,check=True)
        plan=json.loads(result.stdout)
        self.assertIs(plan["GPU_used"],False)
        self.assertEqual(plan["fresh_processes"],4)
        self.assertEqual(plan["status"],"CPU_plan_only")
    def test_no_top_level_gpu_imports_in_any_entry(self):
        for name in ("contract.py","gate.py","worker.py"):
            tree=ast.parse((c.PACKAGE/name).read_text())
            for node in tree.body:
                if isinstance(node,ast.Import):
                    self.assertTrue(all(alias.name.split(".")[0] not in {"torch","cuda","cutlass","triton"} for alias in node.names))
                if isinstance(node,ast.ImportFrom):
                    self.assertNotIn((node.module or "").split(".")[0],{"torch","cuda","cutlass","triton"})

class CLISafety(unittest.TestCase):
    def test_execute_requires_output_and_idle_receipt_before_preflight(self):
        with mock.patch.object(gate,"execute") as execute:
            with self.assertRaises(ValueError):gate.main(["--execute"])
        execute.assert_not_called()
    def test_plan_never_calls_execution_or_nvidia_smi(self):
        with mock.patch.object(gate,"execute") as execute,mock.patch.object(c,"gpu_idle_preflight") as preflight,mock.patch("builtins.print"):
            gate.main([])
        execute.assert_not_called();preflight.assert_not_called()
    def test_wrong_visibility_rejected_without_gpu_query(self):
        with mock.patch.dict(os.environ,{"CUDA_VISIBLE_DEVICES":"4,5,6,7"}):
            with self.assertRaisesRegex(RuntimeError,"visibility"):c.require_execution_environment()
    def test_direct_worker_without_parent_cannot_import_gpu(self):
        args=types.SimpleNamespace(execute=False)
        with self.assertRaises(RuntimeError):worker.child_preflight(args)
        self.assertNotIn("torch",sys.modules)
    def test_busy_gpu_or_live_model_port_refuses(self):
        with mock.patch.object(c.subprocess,"check_output",return_value="123,GPU-fixture"):
            with self.assertRaisesRegex(RuntimeError,"empty"):c.gpu_idle_preflight()
        fake_socket=mock.MagicMock()
        fake_socket.__enter__.return_value.connect_ex.return_value=0
        with mock.patch.object(c.subprocess,"check_output",return_value=""),mock.patch.object(c.socket,"socket",return_value=fake_socket):
            with self.assertRaisesRegex(RuntimeError,"port8001"):c.gpu_idle_preflight()
    def test_idle_receipt_must_be_fresh_and_complete(self):
        with tempfile.TemporaryDirectory(dir=c.ROOT/"runtime/cache/tmp",prefix="fc2-contract-cpu-") as tmp:
            root=pathlib.Path(tmp);(root/"results").mkdir();path=root/"results/idle.json"
            data=dict(checked_epoch=1000,gpu_ids=[4,5,6,7],evidence=["exact-owned-transition.json"],
                      observed_job_inventory_clear=True,all_saved_control_receipts_reconciled=True,
                      no_local_benchmark_controller=True,scheduler_drained=True,model_service_stopped=True)
            path.write_text(json.dumps(data))
            with mock.patch.object(c,"ROOT",root):
                c.validate_idle_receipt(path,now=1050)
                with self.assertRaisesRegex(RuntimeError,"120"):c.validate_idle_receipt(path,now=1200)
                data["scheduler_drained"]=False;path.write_text(json.dumps(data))
                with self.assertRaisesRegex(RuntimeError,"clearance"):c.validate_idle_receipt(path,now=1050)
    def test_output_must_be_new_task4_result_child(self):
        with tempfile.TemporaryDirectory(dir=c.ROOT/"runtime/cache/tmp",prefix="fc2-output-cpu-") as tmp:
            root=pathlib.Path(tmp);(root/"results").mkdir()
            with mock.patch.object(c,"ROOT",root):
                self.assertEqual(c.require_new_output(root/"results/new"),root/"results/new")
                with self.assertRaises(ValueError):c.require_new_output(root/"results")
                with self.assertRaises(ValueError):c.require_new_output(root/"outside")
                (root/"results/old").mkdir()
                with self.assertRaises(ValueError):c.require_new_output(root/"results/old")

if __name__=="__main__":
    unittest.main(verbosity=2)

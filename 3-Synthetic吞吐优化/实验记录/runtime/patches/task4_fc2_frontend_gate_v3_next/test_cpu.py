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


class RevisionCoverageTests(unittest.TestCase):
    def fixtures(self):
        return [dict(key=key,file="outputs/"+key.replace("|","--")+".pt",
                     input_file="inputs/"+key.replace("|","--")+".pt",
                     input_file_sha256="b"*64,output_sha256="c"*64,
                     inputs=dict(x="d"*64,ids="e"*64,routes="f"*64,mapping="a"*64),
                     guards=True,inputs_unchanged=True,finite=True)
                for key in sorted(c.expected_observation_keys())]
    def test_native_small_rows_remain_regression_dense_rows_cover_fc2(self):
        rules=c.native_planner_rules()
        actual=[c.native_expectation(row,rules) for row in c.ROWS]
        self.assertEqual([row["planned_tile_m"] for row in actual],[16,16,16,32,64,64])
        self.assertEqual([row["external_fc2"] for row in actual],[False,False,False,False,True,True])
        self.assertEqual([row["expected_local_routes"] for row in actual],[192,386,768,1706,6432,12864])
        self.assertTrue(all(row["coverage"]=="native_monolithic_regression" for row in actual[:4]))
    def test_child_caches_are_private_even_with_inherited_overrides(self):
        parent=dict(B12X_COMPILE_CACHE_DIR="/shared",CUTE_DSL_CACHE_DIR="/shared-cute",
                    B12X_DYNAMIC_TILE_MN="128,128",CUTLASS_DSL_SOME_OVERRIDE="bad",
                    XDG_CACHE_HOME="/shared-xdg",KEEP="yes")
        left=c.child_environment(parent,pathlib.Path("/arm-a"),101,"GPU-fixture")
        right=c.child_environment(parent,pathlib.Path("/arm-b"),101,"GPU-fixture")
        self.assertEqual(parent["B12X_COMPILE_CACHE_DIR"],"/shared")
        self.assertEqual(left["B12X_COMPILE_CACHE_DIR"],"/arm-a/cache/b12x-compile")
        self.assertNotEqual(left["B12X_COMPILE_CACHE_DIR"],right["B12X_COMPILE_CACHE_DIR"])
        self.assertNotIn("B12X_DYNAMIC_TILE_MN",left)
        self.assertNotIn("CUTLASS_DSL_SOME_OVERRIDE",left)
        self.assertEqual(left["CUDA_DEVICE_ORDER"],"PCI_BUS_ID")
        self.assertEqual(left["KEEP"],"yes")
    def test_every_numeric_graph_and_stream_state_required(self):
        rows=self.fixtures()
        self.assertEqual(len(rows),168+6*2*6+6*2*2)
        self.assertEqual(len(c.validate_observations(rows)),264)
        for broken in [rows[:-1],rows+[rows[-1]],rows[:-1]+[rows[0]]]:
            with self.assertRaises(RuntimeError):c.validate_observations(broken)
    def test_cross_arm_changed_input_mismatch_rejected(self):
        left=self.fixtures();right=copy.deepcopy(left)
        changed=next(row for row in right if row["key"].startswith("graph|"))
        changed["inputs"]["mapping"]="0"*64
        with self.assertRaisesRegex(RuntimeError,"inputs differ"):c.pair_observations(left,right)
    def test_output_schema_and_input_receipts_fail_closed(self):
        for field,value in [("file","../other.pt"),("output_sha256",""),
                            ("input_file","inputs/wrong.pt"),("input_file_sha256",""),
                            ("guards",False)]:
            rows=self.fixtures();rows[0][field]=value
            with self.assertRaises(RuntimeError):c.validate_observations(rows)
    def test_mandatory_public_pin_removal_cannot_be_hidden(self):
        manifest=copy.deepcopy(c.read(c.SOURCE_MANIFEST))
        key=str(c.B12X/"moe/fused_moe/api.py")
        del manifest["sources"][key]
        with self.assertRaisesRegex(RuntimeError,"Mandatory"):c.validate_required_sources(manifest)
    def test_empty_or_removed_source_inventory_rejected(self):
        for inventory in [{},None]:
            manifest=copy.deepcopy(c.read(c.SOURCE_MANIFEST))
            manifest["b12x_python_inventory"]=inventory
            with self.assertRaisesRegex(RuntimeError,"inventory"):c.validate_required_sources(manifest)
    def test_actual_context_uuid_mismatch_and_duplicate_context_rejected(self):
        self.assertTrue(c.require_gpu_uuid("GPU-abc",reported="GPU-abc"))
        self.assertTrue(c.require_gpu_uuid("GPU-abc",compute_rows=[(123,"GPU-abc"),(999,"GPU-other")],pid=123))
        with self.assertRaises(RuntimeError):c.require_gpu_uuid("GPU-abc",reported="GPU-other")
        with self.assertRaises(RuntimeError):c.require_gpu_uuid("GPU-abc",compute_rows=[(123,"GPU-abc"),(123,"GPU-other")],pid=123)
        with self.assertRaises(RuntimeError):c.require_gpu_uuid("GPU-abc")
    def test_graph_contract_includes_after_capture_zero_and_poison_states(self):
        states=c.GRAPH_STATES
        self.assertTrue(any(state["case"]=="nonlocal_only" and state["poison"] for state in states))
        self.assertTrue(any(state["case"]=="invalid_global" and state["poison"] for state in states))
        self.assertTrue(any(state["case"]=="zero_route" and state["poison"] for state in states))
        self.assertTrue(any(state["case"]=="ragged_expert_tail" and state["poison"] for state in states))
        self.assertEqual({state["ownership"] for state in states},{"identity","permuted"})
    def test_planner_rules_reject_changed_upstream_threshold(self):
        path=c.B12X/"moe/fused_moe/_impl.py"
        original=path.read_text()
        def patched_read(target,*args,**kwargs):
            return original.replace("if routed_rows >= 36 * num_experts:","if routed_rows >= 37 * num_experts:") if target==path else real(target,*args,**kwargs)
        real=pathlib.Path.read_text
        c.native_planner_rules.cache_clear()
        with mock.patch.object(pathlib.Path,"read_text",patched_read):
            with self.assertRaisesRegex(RuntimeError,"threshold"):c.native_planner_rules()
        c.native_planner_rules.cache_clear()

class ExactVenvTests(unittest.TestCase):
    def test_system_python_same_resolved_binary_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"exact pinned venv"):
            c.require_venv_identity("/usr/bin/python3",str(c.VENV))
    def test_wrong_prefix_rejected_exact_venv_accepted(self):
        with self.assertRaises(RuntimeError):
            c.require_venv_identity(str(c.VENV_PYTHON),"/usr")
        self.assertTrue(c.require_venv_identity(str(c.VENV_PYTHON),str(c.VENV)))
    def test_child_does_not_inherit_sitecustomize_path(self):
        env=c.child_environment({"PYTHONPATH":"/live/serving","PYTHONHOME":"/bad"},pathlib.Path("/arm"),123,"GPU-fixture")
        self.assertNotIn("PYTHONPATH",env)
        self.assertNotIn("PYTHONHOME",env)
        command=c.arm_command("/usr/bin/python3","/result","mapped_bf16","current",123)
        self.assertEqual(command[0],str(c.VENV_PYTHON))

class V3StrictStreamAndClosure(unittest.TestCase):
    class FakeTensor:
        def __init__(self,values):self.values=list(values)
        def fill_(self,value):self.values=[value]*len(self.values);return self
    def buffers(self):
        return {"out":self.FakeTensor([1.,2.,3.]),"scratch":self.FakeTensor([0]*16)}
    def test_stream_noop_is_rejected_after_poison_in_both_arms(self):
        for arm in ("current","next"):
            left,right=self.buffers(),self.buffers()
            oracle_a,oracle_b=list(left["out"].values),list(right["out"].values)
            c.poison_stream_buffers(left,right)
            # Inject no-op stream execution: stale eager answers cannot remain.
            self.assertFalse(c.compare_metrics(oracle_a,left["out"].values)["passed"],arm)
            self.assertFalse(c.compare_metrics(oracle_b,right["out"].values)["passed"],arm)
            self.assertEqual(set(left["scratch"].values),{0xA5})
            self.assertEqual(set(right["scratch"].values),{0x5A})
    def test_stream_valid_writes_and_cross_arm_comparison(self):
        outputs=[]
        for arm in ("current","next"):
            left,right=self.buffers(),self.buffers();a,b=[1.,2.,3.],[3.,2.,1.]
            c.poison_stream_buffers(left,right)
            left["out"].values=list(a);right["out"].values=list(b)
            self.assertTrue(c.compare_metrics(a,left["out"].values)["passed"])
            self.assertTrue(c.compare_metrics(b,right["out"].values)["passed"])
            outputs.append((left["out"].values,right["out"].values))
        self.assertTrue(all(c.compare_metrics(x,y)["passed"] for x,y in zip(*outputs)))
        self.assertFalse(c.compare_metrics(outputs[0][0],[1.,2.,4.])["passed"])
    def test_both_stream_submissions_and_identity_required(self):
        expected=c.native_expectation(4288)
        cases=[dict(rows=4288,id_bytes=4,case="random",ownership="identity",stage="private_stream",state="stream_a"),
               dict(rows=4288,id_bytes=4,case="ragged_expert_tail",ownership="permuted",stage="private_stream",state="stream_b")]
        records=[dict(origin="task3_fusion_impl._DynamicMoEW4A8Launch",case=case,external_fc2=True,source_m=64) for case in cases]
        self.assertTrue(c.validate_stream_submissions(records,"mapped_bf16",expected,cases))
        for broken in [[],records[:1],records+[records[0]],list(reversed(records))]:
            with self.assertRaises(RuntimeError):c.validate_stream_submissions(broken,"mapped_bf16",expected,cases)
        for field,value in [("origin","wrong"),("external_fc2",False),("source_m",128)]:
            broken=copy.deepcopy(records);broken[1][field]=value
            with self.assertRaises(RuntimeError):c.validate_stream_submissions(broken,"mapped_bf16",expected,cases)
    def test_worker_poison_precedes_event_handoff(self):
        source=(c.PACKAGE/"worker.py").read_text()
        poison=source.index('c.poison_stream_buffers(buffers,other)')
        self.assertLess(source.index('expected_a,expected_b='),poison)
        self.assertLess(poison,source.index('start=torch.cuda.Event();start.record()',poison))
        self.assertIn('c.validate_stream_submissions(RUNTIME_CALLS[initial_stream_calls:]',source)
    def test_all_seven_trees_exactly_required(self):
        for edit in [lambda m:m.update(package_trees={}),lambda m:m["package_trees"].pop(next(iter(m["package_trees"]))),
                     lambda m:m["package_trees"].update({"/extra":{}}),lambda m:m["package_trees"].update({next(iter(m["package_trees"])):{}})]:
            manifest=copy.deepcopy(c.read(c.SOURCE_MANIFEST));edit(manifest)
            with self.assertRaisesRegex(RuntimeError,"seven-package"):c.validate_source_manifest(manifest)
    def test_exact_inherited_and_new_sources_required(self):
        for edit in [lambda m:m["sources"].pop(str(c.PACKAGE/"worker.py")),lambda m:m["sources"].update({"/extra":"0"*64}),
                     lambda m:m["sources"].update({str(c.PACKAGE/"worker.py"):"0"*64})]:
            manifest=copy.deepcopy(c.read(c.SOURCE_MANIFEST));edit(manifest)
            with self.assertRaisesRegex(RuntimeError,"closure drift"):c.validate_source_manifest(manifest)
    def test_untracked_new_harness_member_rejected(self):
        real=pathlib.Path.rglob
        def expanded(path,pattern):
            actual=list(real(path,pattern))
            if path==c.PACKAGE:
                class Extra:
                    def is_file(self):return True
                    def relative_to(self,parent):return pathlib.Path("unexpected-source.py")
                actual.append(Extra())
            return iter(actual)
        with mock.patch.object(pathlib.Path,"rglob",expanded):
            with self.assertRaisesRegex(RuntimeError,"new harness inventory"):c.expected_source_closure()
    def test_trusted_v2_manifest_bytes_are_anchored(self):
        original=c.sha
        for path in [c.TRUSTED_V2_MANIFEST,c.PACKAGE/"inherited-source-manifest.json"]:
            with mock.patch.object(c,"sha",side_effect=lambda p: "0"*64 if pathlib.Path(p)==path else original(p)):
                with self.assertRaisesRegex(RuntimeError,"Trusted frozen"):c.expected_source_closure()

if __name__=="__main__":
    unittest.main(verbosity=2)

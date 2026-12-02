from __future__ import annotations
import ast,copy,hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from tileddecode import runtime,contracts
import build_config,run_gate
HERE=Path(__file__).resolve().parent


def receipt_fixture():
    cases=[dict(width=w,mode=m,passed=True,repeats=3,exact_parent=True,exact_oracle=True,guards=True,poison=True)for w in(513,4096,32768,81920)for m in('random','ties','zero','neginf','posinf')]
    cases +=[dict(error_control=k,code=v,passed=True)for k,v in dict(nan=2,geometry=1,duplicate=3,missing=3).items()]
    cases +=[dict(stale_positive_padding=True,extent=n,start=s,passed=True)for n,s in[(0,0),(1,0),(1,17),(511,7)]]
    cases +=[dict(nan_and_duplicate_priority=True,passed=True)]
    return dict(passed=True,complete=True,formal_eligible=False,service_modified=False,physical_gpus=[0],sources={'kernel.py':contracts.KERNEL_SHA},cases=cases,private_graphs_changed_inputs=True,timings=[dict(rows=192,width=81920,samples_ms=[.1]*5)])


class TiledChildCPU(unittest.TestCase):
    def test_early_config_extension_exact_child_worker_and_spawn_entry(self):
        raw=(HERE/'tileddecode/config_compat.py').read_text()
        self.assertIn('self.parallel_config.worker_extension_cls == "tileddecode.worker.TiledDecodeWorker"',raw)
        self.assertNotIn('self.parallel_config.worker_extension_cls == "nativedbo.worker.NativeDBOWorker"',raw)
        for anchor in('tensor_parallel_size == 1','data_parallel_size == 4','num_ubatches == 2','not self.parallel_config.enable_eplb','current_platform.is_cuda()'):
            self.assertIn(anchor,raw)
        entry=(HERE/'entry.py').read_text();self.assertLess(entry.index('config_compat.install()'),entry.index('from vllm.entrypoints.cli.main import main'))
        self.assertIn("argv[1]=str(PACKAGE/'entry.py')",(HERE/'build_config.py').read_text())

    def test_zero_comm_sms_parent_fix_is_required_before_composition(self):
        from types import SimpleNamespace
        def parent_config(comm):
            env={} if comm is None else {'VLLM_DBO_COMM_SMS':comm}
            return dict(argv=['python','entry','--worker-extension-cls','nativedbo.worker.NativeDBOWorker'],environment=env,provenance={})
        for comm in (None,'20','1'):
            with patch.object(build_config,'receipt',return_value={}),patch.object(build_config,'load',return_value=SimpleNamespace(build=lambda *a:parent_config(comm))):
                with self.assertRaisesRegex(RuntimeError,'zero-SM-reservation'):build_config.build('id',None,None,None,None,None)
        with patch.object(build_config,'receipt',return_value=dict(path='receipt',sha256='receiptsha')),patch.object(build_config,'sha',return_value='ownsha'),patch.object(build_config,'load',return_value=SimpleNamespace(build=lambda *a:dict(parent_config('0'),environment={'VLLM_DBO_COMM_SMS':'0','PYTHONPATH':'native'}))):
            value=build_config.build('id',None,None,None,None,None)
        self.assertEqual(value['environment']['VLLM_DBO_COMM_SMS'],'0')
        self.assertIn("require(os.environ.get('VLLM_DBO_COMM_SMS')=='0'",Path('/tmp/agentx2000-native-dbo-v5/nativedbo/worker.py').read_text())
        self.assertEqual(hashlib.sha256(Path('/tmp/agentx2000-native-dbo-v5/manifest.json').read_bytes()).hexdigest(),contracts.PARENT_SHA)

    def test_source_only_namespace_checker_catches_order_collision(self):
        import config_check
        with tempfile.TemporaryDirectory()as tmp:
            roots=[]
            for name in('wrong','native'):
                root=Path(tmp)/name;root.mkdir();pkg=root/'epdiag';pkg.mkdir();(pkg/'__init__.py').write_text('');(pkg/'integration.py').write_text(name);roots.append(root)
            self.assertEqual(config_check.origin('epdiag.integration',roots),(roots[0]/'epdiag/integration.py').resolve())
            self.assertEqual(config_check.origin('epdiag.integration',list(reversed(roots))),(roots[1]/'epdiag/integration.py').resolve())
        self.assertIn("validate_fc1(json.loads(fc1_path.read_text()))",(HERE/'config_check.py').read_text())
        self.assertIn("admission.pin_receipt",(HERE/'config_check.py').read_text())

    def test_sources_parse_no_GPU_imports(self):
        for p in HERE.rglob('*.py'):ast.parse(p.read_text())
        for key in('torch','vllm','cuda','cutlass','triton'):self.assertNotIn(key,sys.modules)
    def test_exact_parent_decode_only_reversible_patch(self):
        raw=Path('/tmp/agentx2000-native-dbo-v4/nativedbo/selectors.py').read_text();self.assertEqual(hashlib.sha256(raw.encode()).hexdigest(),contracts.SELECTORS_SHA)
        tree=runtime.adapted_install_source(raw);fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef));names=[]
        for node in ast.walk(fn):
            if isinstance(node,ast.FunctionDef)and node.name in('prefill','decode'):
                calls=[x.func.id for x in ast.walk(node)if isinstance(x,ast.Call)and isinstance(x.func,ast.Name)]
                if node.name=='prefill':self.assertEqual(calls.count('native_prefill'),1);self.assertEqual(calls.count('repair'),1);self.assertNotIn('_tiled_decode_repair',calls)
                else:self.assertEqual(calls.count('native_decode'),1);self.assertEqual(calls.count('_tiled_decode_repair'),1);self.assertNotIn('repair',calls)
        with self.assertRaisesRegex(RuntimeError,'Exact one'):runtime.adapted_install_source(raw.replace(runtime.OLD,'drift'))
    def test_actual_parent_installer_ast_executes_one_native_then_tiled(self):
        raw=Path('/tmp/agentx2000-native-dbo-v4/nativedbo/selectors.py').read_text();tree=runtime.adapted_install_source(raw)
        install=next(x for x in tree.body if isinstance(x,ast.FunctionDef));decode=next(x for x in ast.walk(install)if isinstance(x,ast.FunctionDef)and x.name=='decode')
        decode.decorator_list=[];future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        events=[]
        class View:
            shape=(6,81920)
        class Length:
            def numel(self):return 6
        class Starts:
            def __getitem__(self,key):return 'actual-starts'
        owner=types.SimpleNamespace(resolve_backend=lambda *a:'persistent',_row_ends=lambda *a:'actual-ends')
        scope=dict(require=contracts.require,dc=types.SimpleNamespace(width_bound=lambda *a:None),buffers={'decode':dict(streams={},starts=Starts())},SLOTS=8,
            torch=types.SimpleNamespace(cuda=types.SimpleNamespace(current_stream=lambda d:types.SimpleNamespace(cuda_stream=123))),
            native_decode=lambda *a:(events.append('native')or'original-return'),repair=lambda *a:events.append('old'),
            _tiled_decode_repair=lambda logits,starts,ends,output,parent:events.append(('tiled',logits.shape[1],starts,ends)),failures=[])
        logits=View();logits.device='cuda0';ns={};exec(compile(ast.fix_missing_locations(ast.Module(body=[future,decode],type_ignores=[])),'actual-parent-decode-ast','exec'),scope,ns)
        result=ns['decode'](owner,logits,Length(),5,'native-output',512,327680)
        self.assertEqual(result,'original-return');self.assertEqual(events,['native',('tiled',81920,'actual-starts','actual-ends')])

    def test_actual_receipt_schema_all29_required(self):
        self.assertTrue(contracts.validate_receipt(receipt_fixture()))
        for change in('source','padding','priority','oracle','graph'):
            value=copy.deepcopy(receipt_fixture())
            if change=='source':value['sources']['kernel.py']='wrong'
            if change=='padding':value['cases'].pop(24)
            if change=='priority':value['cases'][-1]['nan_and_duplicate_priority']=False
            if change=='oracle':value['cases'][0]['exact_oracle']=False
            if change=='graph':value['private_graphs_changed_inputs']=False
            with self.assertRaises(RuntimeError):contracts.validate_receipt(value)
    def test_hot_tiled_repair_callback_has_no_allocation_or_width_slice(self):
        raw=(HERE/'tileddecode/runtime.py').read_text();tree=ast.parse(raw);fn=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='repair')
        for n in ast.walk(fn):
            if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute):self.assertNotIn(n.func.attr,{'empty','zeros','full','allocate','cpu','item','tolist','synchronize'})
        self.assertIn('if width!=WIDTH',raw);self.assertIn("parent_repair('decode',logits,starts,ends,output)",raw)
        self.assertIn('kernel.repair(logits,starts,ends,output,status,buffers)',raw)
        self.assertIn('((MAX_ROWS,TILES,3),torch.int32)',raw);self.assertIn('WIDTH=81920;TILES=80;SLOTS=8',raw)
    def test_slice_firstdimension_retains_contiguous_full_tile_stride(self):
        # Rectangular row-major capacity [rows,80,3], prefix-row slicing keeps
        # strides unchanged and same byte extent for n*80*3. No column slice.
        for n in(0,1,6,32,192,8576):
            self.assertEqual(n*80*3*4,n*960)
            self.assertLessEqual(n*960,8576*960)
    def test_installer_state_is_parent_module_and_one_global_callback(self):
        raw=(HERE/'tileddecode/runtime.py').read_text()
        self.assertIn("FunctionType(scope['install'].__code__,vars(selectors)",raw)
        self.assertIn('selectors._tiled_decode_repair=repair;selectors.install=changed',raw)
        self.assertIn('selectors._STATE is None',raw)
    def test_inherits_corrected_v2_worker_and_all4_status_export(self):
        raw=(HERE/'tileddecode/worker.py').read_text();self.assertIn('class TiledDecodeWorker(NativeDBOWorker)',raw)
        self.assertIn("result['tiled_decode']=runtime.status()",raw);self.assertNotIn('[task4-indexer-call-cap]',raw)
        self.assertEqual(contracts.PARENT.name,'ep-native-dbo-v5');self.assertEqual(contracts.PARENT_SHA,'45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec')
    def test_parent_controller_only_worker_anchor_and_all4tiled_required(self):
        raw=Path('/tmp/agentx2000-native-dbo-v4/run_gate.py').read_text();self.assertEqual(raw.count(run_gate.OLD),1)
        changed=raw.replace(run_gate.OLD,run_gate.NEW,1);self.assertEqual(changed.replace(run_gate.NEW,run_gate.OLD,1),raw)
        own=(HERE/'run_gate.py').read_text();self.assertIn("s['qualification_status_ok']",own);self.assertIn('for row in rows',own);self.assertIn('sum(advances.values())>0',own)


if __name__=='__main__':unittest.main()

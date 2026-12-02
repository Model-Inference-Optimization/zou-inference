"""CPU integration regression of actual combined worker/config/gate source."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from raggedtiled import contracts, config_compat
import build_config
import config_check
import launch
import run_gate

HERE = Path(__file__).resolve().parent
RAGGED = Path('/tmp/agentx2000-native-ragged-v1')
TILED = Path('/tmp/agentx2000-native-dbo-tiled-v4')
NATIVE = Path('/tmp/agentx2000-native-dbo-v5')


class CombinedCPU(unittest.TestCase):
    def worker_fixture(self, failing=False):
        events = []
        class Parent:
            def init_worker_extension(self):
                events.append(('parent', self.vllm_config.parallel_config.worker_extension_cls))
                if failing:
                    raise ValueError('parent-failure')
            def task4_native_dbo_begin_validation(self):
                events.append('parent-validation')
                return 'parent-status'
            def task4_native_dbo_status(self, directory=None):
                events.append(('parent-status', directory))
                return dict(rank=2, generation='own-generation', active=True)
        ragged = types.SimpleNamespace(
            install=lambda worker: events.append(('ragged', worker.vllm_config.parallel_config.worker_extension_cls)),
            status=lambda: dict(active=True, role='ragged'))
        tiled = types.SimpleNamespace(
            install_before_parent=lambda worker: events.append(('tiled', worker.vllm_config.parallel_config.worker_extension_cls)),
            begin_validation=lambda: events.append('tiled-validation') or 'tiled-status',
            status=lambda: dict(active=True, role='tiled'))
        modules = {'nativedbo': types.ModuleType('nativedbo'),
            'nativedbo.worker': types.SimpleNamespace(NativeDBOWorker=Parent),
            'raggeddbo': types.SimpleNamespace(runtime=ragged),
            'tileddecode': types.SimpleNamespace(runtime=tiled)}
        ns = dict(__name__='raggedtiled.test_worker', __package__='raggedtiled')
        with patch.dict(sys.modules, modules):
            exec(compile((HERE / 'raggedtiled/worker.py').read_text(), str(HERE/'raggedtiled/worker.py'), 'exec'), ns)
        ns['verify'] = lambda: events.append('verify')
        ns['sha'] = lambda path: 'manifest'
        ns['print'] = lambda *args, **kwargs: None
        worker = ns['RaggedTiledWorker']()
        worker.vllm_config = types.SimpleNamespace(parallel_config=types.SimpleNamespace(
            worker_extension_cls=contracts.WORKER, data_parallel_rank=2))
        return worker, ns, events

    def test_actual_worker_installs_in_order_parent_once_identity_restored(self):
        worker, ns, events = self.worker_fixture()
        with patch.dict('os.environ', TASK4_LAUNCH_GENERATION='own-generation'):
            worker.init_worker_extension()
        self.assertEqual(events, ['verify', ('tiled', contracts.WORKER),
            ('parent', 'nativedbo.worker.NativeDBOWorker'), ('ragged', contracts.WORKER)])
        self.assertEqual(worker.vllm_config.parallel_config.worker_extension_cls, contracts.WORKER)
        worker, ns, events = self.worker_fixture(failing=True)
        with self.assertRaisesRegex(ValueError, 'parent-failure'):
            worker.init_worker_extension()
        self.assertEqual(worker.vllm_config.parallel_config.worker_extension_cls, contracts.WORKER)
        self.assertNotIn(('ragged', contracts.WORKER), events)

    def test_actual_worker_validation_once_and_combined_export(self):
        worker, ns, events = self.worker_fixture()
        self.assertEqual(worker.task4_native_dbo_begin_validation(), dict(parent='parent-status', tiled='tiled-status'))
        self.assertEqual(events, ['parent-validation', 'tiled-validation'])
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp).resolve()
            generation = results/'own-generation'
            generation.mkdir()
            ns['RESULTS'] = results
            out = generation/'dbo-status-check'
            value = worker.task4_native_dbo_status(out)
            self.assertEqual(value['ragged']['role'], 'ragged')
            self.assertEqual(value['tiled_decode']['role'], 'tiled')
            self.assertEqual(json.loads((out/'rank2.json').read_text()), value)
            with self.assertRaises(FileExistsError):
                worker.task4_native_dbo_status(out)
            with self.assertRaisesRegex(RuntimeError, 'Own fresh'):
                worker.task4_native_dbo_status(results/'dbo-status-outside')

    def test_immutable_package_manifests_match_and_no_runtime_copy(self):
        for path, digest in ((RAGGED, contracts.RAGGED_SHA), (TILED, contracts.TILED_SHA), (NATIVE, contracts.PARENT_SHA)):
            self.assertEqual(contracts.sha(path/'manifest.json'), digest)
            contracts.package(path, digest)
        self.assertEqual(list((HERE/'raggedtiled').glob('runtime.py')), [])
        worker = (HERE/'raggedtiled/worker.py').read_text()
        self.assertIn('from raggeddbo import runtime as ragged', worker)
        self.assertIn('from tileddecode import runtime as tiled', worker)

    def test_builder_actual_parent_once_env_order_and_zero_sms(self):
        def parent(comm='0'):
            return dict(argv=['python', 'entry', '--worker-extension-cls', 'nativedbo.worker.NativeDBOWorker'],
                environment=dict(VLLM_DBO_COMM_SMS=comm, PYTHONPATH='native:epdiag:fc1'), provenance={})
        calls = []
        def build(*args):
            calls.append(args)
            return parent()
        with (patch.object(build_config, 'tiled_receipt', return_value=dict(path='/gate', sha256='gatehash')),
              patch.object(build_config, 'load', return_value=types.SimpleNamespace(build=build)),
              patch.object(build_config, 'sha', return_value='ownhash')):
            value = build_config.build('run', 1, 2, 3, 4, 5)
        self.assertEqual(calls, [('run', 1, 2, 3, 4)])
        self.assertEqual(value['argv'][value['argv'].index('--worker-extension-cls')+1], contracts.WORKER)
        self.assertEqual(value['argv'][1], str(contracts.PACKAGE/'entry.py'))
        env = value['environment']
        self.assertEqual(env['TASK4_NATIVE_RAGGED_SHA256'], contracts.RAGGED_SHA)
        self.assertEqual(env['TASK4_TILED_DECODE_SHA256'], contracts.TILED_SHA)
        self.assertEqual(env['PYTHONPATH'].split(':')[:3], list(map(str,(contracts.PACKAGE, contracts.RAGGED, contracts.TILED))))
        self.assertFalse(value['provenance']['ragged_tiled']['combined_runtime_qualified'])
        for invalid in ('1', '20', None):
            with patch.object(build_config,'tiled_receipt',return_value={}), patch.object(build_config,'load',return_value=types.SimpleNamespace(build=lambda *a:parent(invalid))):
                with self.assertRaisesRegex(RuntimeError, 'zero SM reservation'):
                    build_config.build('run',1,2,3,4,5)

    def test_exact_ragged_controller_only_identity_changes(self):
        raw = (RAGGED/'run_gate.py').read_text()
        changed = run_gate.adapted_controller(raw)
        self.assertIn('pool.submit(submit,item)', changed)
        self.assertNotIn('pool.submit(item)', changed)
        self.assertIn('relative_l2_max=.03', changed)
        self.assertIn('cosine_min=.999', changed)
        self.assertIn('prepared_ragged_steps', changed)
        self.assertIn('for lane in range(2)', changed)
        self.assertEqual(changed.replace(contracts.WORKER,run_gate.OLD_WORKER).replace(run_gate.NEW_VERIFY,run_gate.OLD_VERIFY),raw)
        with self.assertRaisesRegex(RuntimeError,'identity anchors'):
            run_gate.adapted_controller(raw.replace(run_gate.OLD_VERIFY,'bad'))

    def test_tiled_sticky_status_and_each_rank_activation_not_aggregate(self):
        def row(rank):
            return dict(rank=rank, tiled_decode=dict(active=True,qualification_status_ok=True,guards=True,
                error_code=0,failures=[],rank=rank,generation='generation',fullwidth=81920,
                prefill_parent_unchanged=True,calls=4))
        before = [row(rank) for rank in range(4)]
        after = copy.deepcopy(before)
        for item in after:
            item['tiled_decode']['calls'] += 2
            run_gate.checked_tiled(item, Path('/results/generation'))
        self.assertEqual(len(run_gate.activation(before,after)),4)
        after[3]['tiled_decode']['calls'] = 4
        with self.assertRaisesRegex(RuntimeError,'every rank'):
            run_gate.activation(before,after)
        for key,value in [('error_code',2),('guards',False),('qualification_status_ok',False),('generation','wrong')]:
            changed = row(0)
            changed['tiled_decode'][key] = value
            with self.assertRaisesRegex(RuntimeError,'sticky status'):
                run_gate.checked_tiled(changed,Path('/results/generation'))

    def test_actual_gate_binding_executes_original_ragged_module_and_retains_failures(self):
        original_type = types.ModuleType
        created = []
        contract_module = original_type('raggeddbo.contracts')
        for name in ('W','RESULTS','PACKAGE','PARENT','verify','sha','require'):
            setattr(contract_module,name,getattr(contracts,name))
        pkg = original_type('raggeddbo')
        pkg.__path__ = []
        def module_type(name):
            obj=original_type(name)
            if name == '_combined_original_ragged_gate':
                created.append(obj)
            return obj
        config=dict(id='generation',environment=dict(TASK4_STABLE_CUTOFF_GATE='/prefill',
            TASK4_STABLE_DECODE_GATE='/decode',TASK4_EP_DIAG_FC1_GATE='/fc1',
            TASK4_MOE_ADMISSION_RECEIPT='/admission',TASK4_TILED_DECODE_GATE='/tiled',
            TASK4_TILED_DECODE_GATE_SHA256='hash',TASK4_RAGGED_TILED_SHA256='own'))
        def stop_rpc(*args):
            raise ValueError('bounded-fault-injection')
        with tempfile.TemporaryDirectory() as tmp:
            directory=Path(tmp)
            fixture=directory/'fixture.json'
            fixture.write_text('{}')
            (directory/'effective-config.json').write_text(json.dumps(config))
            (directory/'source-manifest.json').write_text(json.dumps({'/tiled':'hash'}))
            prior=list(sys.path)
            original_adapter=run_gate.adapted_controller
            def controller_adapter(raw):
                output=original_adapter(raw)
                # Only tests replace I/O at module end; production adapter stays exact.
                return output+'\nrpc = _test_stop_rpc\nsnapshot = lambda directory: {}\n'
            # Supply fault injection via builtins so actual module still loads real source.
            import builtins
            try:
                with (patch.object(run_gate,'RAGGED',RAGGED),patch.object(run_gate,'package',return_value={}),
                      patch.object(run_gate,'verify',return_value={}) as checked_verify,
                      patch.object(run_gate,'sha',return_value='hash'),
                      patch.object(run_gate,'tiled_receipt',return_value=dict(path='/tiled',sha256='hash')),
                      patch.object(run_gate.build_config,'build',return_value=config),
                      patch.object(run_gate,'adapted_controller',side_effect=controller_adapter),
                      patch.dict(sys.modules,{'raggeddbo':pkg,'raggeddbo.contracts':contract_module}),
                      patch.object(types,'ModuleType',side_effect=module_type),
                      patch.object(builtins,'_test_stop_rpc',stop_rpc,create=True)):
                    with self.assertRaisesRegex(ValueError,'bounded-fault-injection'):
                        run_gate.run(directory,fixture)
            finally:
                sys.path[:]=prior
            self.assertTrue((directory/'ragged-tiled-controller-failure.json').is_file())
            self.assertFalse((directory/'ragged-tiled-controller-complete.json').exists())
            self.assertEqual(created[0].WORKER,contracts.WORKER)
            self.assertEqual(created[0].PACKAGE,contracts.PACKAGE)
            self.assertIs(created[0].verify,checked_verify)

    def test_config_extension_only_combined_and_entry_precedes_vllm(self):
        raw = (HERE/'raggedtiled/config_compat.py').read_text()
        self.assertEqual(raw.count(contracts.WORKER),1)
        self.assertNotIn('worker_extension_cls == "raggeddbo.worker.RaggedDBOWorker"',raw)
        self.assertNotIn('worker_extension_cls == "tileddecode.worker.TiledDecodeWorker"',raw)
        for anchor in ('tensor_parallel_size == 1','data_parallel_size == 4','num_ubatches == 2',"TASK4_RAGGED_TILED",'current_platform.is_cuda()'):
            self.assertIn(anchor,raw)
        entry=(HERE/'entry.py').read_text()
        self.assertLess(entry.index('verify(os.environ'),entry.index('config_compat.install()'))
        self.assertLess(entry.index('config_compat.install()'),entry.index('from vllm.entrypoints.cli.main'))

    def test_actual_namespace_checker_detects_shadowing(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots=[]
            for label in ('wrong','native'):
                root=Path(tmp)/label
                (root/'epdiag').mkdir(parents=True)
                (root/'epdiag/__init__.py').write_text('')
                (root/'epdiag/integration.py').write_text(label)
                roots.append(root)
            self.assertEqual(config_check.origin('epdiag.integration',roots),(roots[0]/'epdiag/integration.py').resolve())
            self.assertEqual(config_check.origin('epdiag.integration',roots[::-1]),(roots[1]/'epdiag/integration.py').resolve())
        source=(HERE/'config_check.py').read_text()
        for module in ('raggeddbo.runtime','tileddecode.runtime','epdiag.integration','fc1det.integration','moestream.runtime'):
            self.assertIn(module,source)
        self.assertIn('actual_VllmConfig_instantiated=False',source)

    def test_actual_launcher_delegation_locks_all_packages_without_start(self):
        source=(HERE/'launch.py').read_text()
        self.assertIn("module.build_config.build = lambda run, *args: build(run)",source)
        self.assertIn("locked.update(verify(env['TASK4_RAGGED_TILED_SHA256']))",source)
        self.assertNotIn('stop_processes=True',source)
        self.assertNotIn('Popen(',source)
        self.assertIn("return module.launch(config, True)",source)

    def test_launcher_runs_actual_native_delegate_with_child_builder_and_locks(self):
        config = dict(id='generation', environment=dict(
            TASK4_STABLE_CUTOFF_GATE='/prefill', TASK4_STABLE_DECODE_GATE='/decode',
            TASK4_EP_DIAG_FC1_GATE='/fc1', TASK4_MOE_ADMISSION_RECEIPT='/admission',
            TASK4_TILED_DECODE_GATE='/tiled', TASK4_TILED_DECODE_GATE_SHA256='gatehash',
            TASK4_RAGGED_TILED_SHA256='combinedhash', TASK4_NATIVE_DBO_SHA256='parenthash'))
        observed = []
        native_ancestor = types.SimpleNamespace()
        def final_launch(path, execute):
            self.assertTrue(execute)
            self.assertEqual(native_ancestor.make_config('generation'),config)
            self.assertEqual(native_ancestor.verify_package(),{'parent':'parenthash','combined':'combinedhash','/tiled':'gatehash',
                '/prefill':'sourcehash','/decode':'sourcehash','/fc1':'sourcehash','/admission':'sourcehash'})
            observed.append('launched')
            return 'delegate-result'
        native_ancestor.launch = final_launch
        original_factory = importlib.util.spec_from_file_location
        original_module = importlib.util.module_from_spec
        def factory(name,path,*args,**kwargs):
            if name == '_native_dbo_parent_launcher':
                return types.SimpleNamespace(name=name,loader=types.SimpleNamespace(exec_module=lambda m:None),fake=True)
            if name == 'build_config' and Path(path) != NATIVE/'build_config.py':
                return types.SimpleNamespace(name=name,loader=types.SimpleNamespace(exec_module=lambda m:None),fake_builder=True)
            return original_factory(name,path,*args,**kwargs)
        def module(spec):
            if getattr(spec,'fake',False):
                return native_ancestor
            if getattr(spec,'fake_builder',False):
                return types.SimpleNamespace(build=lambda *args:None)
            return original_module(spec)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'config.json'
            path.write_text(json.dumps(config))
            with (patch.object(launch,'PARENT',NATIVE),
                  patch.object(launch.build_config,'build',return_value=config),
                  patch.object(launch,'verify',return_value={'combined':'combinedhash'}),
                  patch.object(launch,'tiled_receipt',return_value=dict(path='/tiled',sha256='gatehash')),
                  patch.dict(sys.modules,{'nativedbo':types.ModuleType('nativedbo'),
                    'nativedbo.contracts':types.SimpleNamespace(W=contracts.W,PACKAGE=contracts.PARENT,
                        verify=lambda expected:{'parent':expected},sha=lambda path:'sourcehash',require=contracts.require)}),
                  patch.object(importlib.util,'spec_from_file_location',side_effect=factory),
                  patch.object(importlib.util,'module_from_spec',side_effect=module)):
                self.assertEqual(launch.launch(path,True),'delegate-result')
        self.assertEqual(observed,['launched'])

    def test_all_sources_parse_and_no_gpu_runtime_imports(self):
        for source in HERE.rglob('*.py'):
            ast.parse(source.read_text())
        for module in ('torch','vllm','cuda','cutlass','triton'):
            self.assertNotIn(module,sys.modules)


if __name__ == '__main__':
    unittest.main()

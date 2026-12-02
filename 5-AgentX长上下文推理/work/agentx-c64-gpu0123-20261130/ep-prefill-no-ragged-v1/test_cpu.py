"""Focused CPU execution of exact parent diff/init/import/config contracts."""
import ast,copy,importlib.util,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from raggedoff import contracts
import build_config,config_check
HERE=Path(__file__).resolve().parent;PARENT=Path('/tmp/agentx2000-prefill-tiled-v3')
class NoRaggedCPU(unittest.TestCase):
 def test_exact_parent_manifest_and_worker_sha(self):
  contracts.package(PARENT,contracts.PARENT_SHA);self.assertEqual(contracts.sha(PARENT/'prefilltiled/worker.py'),contracts.WORKER_SHA)
 def test_source_diff_only_install_removed_plus_identity_status(self):
  raw=(PARENT/'prefilltiled/worker.py').read_text()
  changed=raw.replace('  self._ragged=ragged.install(self)\n','').replace('class PrefillTiledWorker(NativeDBOWorker):','class PrefillNoRaggedWorker(NativeDBOWorker):').replace('from . import runtime as prefill','from prefilltiled import runtime as prefill').replace('ragged=ragged.status()','ragged=dict(active=False,reason="disabled_by_explicit_ablation")')
  self.assertEqual((HERE/'raggedoff/worker.py').read_text(),changed)
  original=ast.parse(raw);new=ast.parse(changed)
  oldinit=next(n for n in ast.walk(original)if isinstance(n,ast.FunctionDef)and n.name=='init_worker_extension')
  newinit=next(n for n in ast.walk(new)if isinstance(n,ast.FunctionDef)and n.name=='init_worker_extension')
  oldinit.body=[n for n in oldinit.body if not(isinstance(n,ast.Assign)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Attribute)and n.value.func.attr=='install'and isinstance(n.value.func.value,ast.Name)and n.value.func.value.id=='ragged')]
  self.assertEqual(ast.dump(oldinit),ast.dump(newinit))
 def test_actual_init_native_parentonce_tiled_preserved_no_ragged_calls(self):
  events=[]
  class Native:
   def init_worker_extension(self):events.append(('native',self.vllm_config.parallel_config.worker_extension_cls))
   def task4_native_dbo_begin_validation(self):events.append('native-boundary');return 'native'
   def task4_native_dbo_status(self,directory=None):return dict(rank=0,generation='run')
  ragged=types.SimpleNamespace(install=lambda *a:events.append('BAD-ragged-install'),status=lambda:events.append('BAD-ragged-status'))
  decode=types.SimpleNamespace(install_before_parent=lambda w:events.append('decode'),begin_validation=lambda:events.append('decode-boundary'),status=lambda:dict(active=True))
  prefill=types.SimpleNamespace(install_after_decode=lambda w:events.append('prefill'),begin_validation=lambda:events.append('prefill-boundary'),status=lambda:dict(active=True))
  modules={'nativedbo':types.ModuleType('nativedbo'),'nativedbo.worker':types.SimpleNamespace(NativeDBOWorker=Native),'raggeddbo':types.SimpleNamespace(runtime=ragged),'tileddecode':types.SimpleNamespace(runtime=decode),'prefilltiled':types.SimpleNamespace(runtime=prefill)}
  ns=dict(__name__='raggedoff.test_worker',__package__='raggedoff')
  with patch.dict(sys.modules,modules):exec(compile((HERE/'raggedoff/worker.py').read_text(),'actual-no-ragged-worker','exec'),ns)
  ns['verify']=lambda:None;ns['sha']=lambda p:'sha';ns['print']=lambda *a,**k:None
  obj=ns['PrefillNoRaggedWorker']();obj.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(worker_extension_cls=contracts.WORKER,data_parallel_rank=0))
  with patch.dict(os.environ,TASK4_LAUNCH_GENERATION='run'):obj.init_worker_extension()
  self.assertEqual(events,['decode','prefill',('native','nativedbo.worker.NativeDBOWorker')]);self.assertEqual(obj.vllm_config.parallel_config.worker_extension_cls,contracts.WORKER)
  obj.task4_native_dbo_begin_validation();self.assertEqual(events[-3:],['native-boundary','decode-boundary','prefill-boundary'])
  value=obj.task4_native_dbo_status();self.assertEqual(value['ragged'],dict(active=False,reason='disabled_by_explicit_ablation'))
  with patch.object(Native,'init_worker_extension',side_effect=ValueError('fault')):
   with self.assertRaisesRegex(ValueError,'fault'):obj.init_worker_extension()
  self.assertEqual(obj.vllm_config.parallel_config.worker_extension_cls,contracts.WORKER);self.assertFalse(any('BAD' in str(x)for x in events))
 def test_actual_parent_builder_cleanimport(self):
  with patch.object(contracts,'PARENT',PARENT):m=contracts.parent_builder()
  self.assertEqual(m.build.__code__.co_filename,str(PARENT/'build_config.py'))
 def test_builder_engine_unchanged_and_ragged_optin_absent(self):
  cfg=dict(argv=['python','entry','--worker-extension-cls','prefilltiled.worker.PrefillTiledWorker','--enable-dbo','--max-num-seqs','32'],environment=dict(VLLM_DBO_COMM_SMS='0',TASK4_MOE_STREAMS='1',TASK4_NATIVE_RAGGED='1',TASK4_NATIVE_RAGGED_SHA256='old',PYTHONPATH='original'),provenance={})
  with patch.object(build_config,'parent_builder',return_value=types.SimpleNamespace(build=lambda *a:copy.deepcopy(cfg))),patch.object(build_config,'sha',return_value='new'):v=build_config.build('run',1,2,3,4,5,6)
  expected=cfg['argv'][:];expected[1]=str(contracts.PACKAGE/'entry.py');expected[3]=contracts.WORKER;self.assertEqual(v['argv'],expected)
  for k in('TASK4_NATIVE_RAGGED','TASK4_NATIVE_RAGGED_SHA256'):self.assertNotIn(k,v['environment'])
  self.assertEqual(v['environment']['TASK4_MOE_STREAMS'],'1');self.assertEqual(v['environment']['VLLM_DBO_COMM_SMS'],'0')
 def test_exact_no_ragged_compat_and_entry_order(self):
  text=(HERE/'raggedoff/config_compat.py').read_text();self.assertEqual(text.count(contracts.WORKER),1);self.assertIn("os.environ.get('TASK4_NATIVE_RAGGED') is not None",text)
  self.assertIn('_task4_native_dbo_config_compat',text);self.assertNotIn('_task4_packet_dbo_config_compat',text)
  entry=(HERE/'entry.py').read_text();self.assertLess(entry.index('config_compat.install()'),entry.index('from vllm.entrypoints.cli.main'))
 def test_real_namespace_checker(self):
  with tempfile.TemporaryDirectory()as tmp:
   root=Path(tmp);(root/'prefilltiled').mkdir();(root/'prefilltiled/__init__.py').write_text('');(root/'prefilltiled/runtime.py').write_text('')
   self.assertEqual(config_check.origin('prefilltiled.runtime',[root]),(root/'prefilltiled/runtime.py').resolve())
 def test_allsource_parse_noGPUimports(self):
  for p in HERE.rglob('*.py'):ast.parse(p.read_text())
  for name in('torch','vllm','cuda','triton','cutlass'):self.assertNotIn(name,sys.modules)
if __name__=='__main__':unittest.main()

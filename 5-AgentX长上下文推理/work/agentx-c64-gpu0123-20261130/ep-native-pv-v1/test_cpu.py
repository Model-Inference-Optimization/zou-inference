import ast,copy,importlib.util,json,os,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from pvchild import contracts,runtime
import build_config,config_check,run_gate
HERE=Path(__file__).resolve().parent
PARENT=Path('/tmp/agentx2000-native-dbo-v5')

class NativePVCPU(unittest.TestCase):
 def test_actual_original12case_gate_byteexact_rejects_weaker_evidence(self):
  g=json.loads((HERE/'source-evidence/gate.json').read_text());m=json.loads((HERE/'source-evidence/manifest.json').read_text())
  self.assertEqual(contracts.sha(HERE/'source-evidence/gate.json'),contracts.GATE_SHA)
  self.assertTrue(contracts.validate_receipt(g,m))
  for kind in('missing','byte','history','graph','source'):
   v=copy.deepcopy(g)
   if kind=='missing':v['cases'].pop()
   if kind=='byte':v['cases'][0]['checks'][0]['output_bytes_equal']=False
   if kind=='history':v['cases'][0]['history1_KV_isolation']=False
   if kind=='graph':v['cases'][0]['checks'][-1]['reference_graph_vs_fresh_eager']=False
   if kind=='source':v['modules']['candidate_name']='bad'
   with self.assertRaises(RuntimeError):contracts.validate_receipt(v,m)
 def test_full_original63candidate_sources_match(self):
  root=Path('/tmp/zou-inference-check.pcIdtQ/repo/5-AgentX长上下文推理/runtime/patches/task4_attention_second')
  m=json.loads((root/'manifest.json').read_text());self.assertEqual(len(m['candidate_sha256']),63)
  for rel,want in m['candidate_sha256'].items():self.assertEqual(contracts.sha(root/rel),want)
  for name in('manifest.json','integration.py','serving.py'):self.assertEqual(contracts.sha(HERE/'source-evidence'/name),contracts.PINS[contracts.PATCH/name])
 def test_actual_native_controller_preserves_fullcontract_and_fixes_submit(self):
  raw=(PARENT/'run_gate.py').read_text();changed=run_gate.adapt(raw);ast.parse(changed)
  self.assertIn('pool.submit(submit,item)',changed);self.assertNotIn('pool.submit(item)',changed)
  for token in('relative_l2_max=.03','cosine_min=.999',"completion_tokens']==128","cached_tokens']==0",'a==b'):self.assertIn(token,changed)
  with self.assertRaisesRegex(RuntimeError,'anchors'):run_gate.adapt(raw.replace('pool.submit(item)','changed'))
 def test_actual_worker_calls_pv_then_parent_once_and_restores_on_failure(self):
  calls=[]
  class Parent:
   def init_worker_extension(self):calls.append(('parent',self.vllm_config.parallel_config.worker_extension_cls))
   def task4_native_dbo_status(self,directory=None):return dict(rank=1,generation='generation')
  module=types.ModuleType('nativedbo');module.__path__=[]
  ns=dict(__name__='pvchild.test_worker',__package__='pvchild')
  with patch.dict(sys.modules,{'nativedbo':module,'nativedbo.worker':types.SimpleNamespace(NativeDBOWorker=Parent)}):exec(compile((HERE/'pvchild/worker.py').read_text(),'actual-pv-worker','exec'),ns)
  ns['verify']=lambda:calls.append('verify');ns['sha']=lambda p:'sha';ns['print']=lambda *a,**k:None
  obj=ns['NativePVWorker']();obj.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(worker_extension_cls=contracts.WORKER,data_parallel_rank=1))
  with patch.object(runtime,'install',side_effect=lambda w:calls.append('pv')or dict(active=True)),patch.dict(os.environ,TASK4_LAUNCH_GENERATION='generation'):obj.init_worker_extension()
  self.assertEqual(calls,['verify','pv',('parent','nativedbo.worker.NativeDBOWorker')]);self.assertEqual(obj.vllm_config.parallel_config.worker_extension_cls,contracts.WORKER)
  with patch.object(Parent,'init_worker_extension',side_effect=ValueError('fault')),patch.object(runtime,'install',return_value={}):
   with self.assertRaisesRegex(ValueError,'fault'):obj.init_worker_extension()
  self.assertEqual(obj.vllm_config.parallel_config.worker_extension_cls,contracts.WORKER)
 def test_actual_runtime_original_loader_sharedfactory_and_rankactivation(self):
  old=lambda:None;observed=lambda:None
  mla=types.ModuleType('flashinfer.jit.mla');mla.__file__=str(contracts.SITE/'jit/mla.py');mla.gen_sparse_mla_sm120_module=old
  execution=types.ModuleType('flashinfer.mla._sparse_mla_sm120._execution');execution.__file__=str(contracts.SITE/'mla/_sparse_mla_sm120/_execution.py');execution.gen_sparse_mla_sm120_module=old
  serving=types.ModuleType('task4_attention_second.serving');serving.__file__=str(contracts.PATCH/'serving.py');serving._STATE=None
  value=dict(active=True,module_name=contracts.MODULE,gate_sha256=contracts.GATE_SHA,module_loaded=False,stats=dict(factory_calls=0))
  def install():mla.gen_sparse_mla_sm120_module=execution.gen_sparse_mla_sm120_module=observed;return value
  serving.install=install;serving.status=lambda:dict(value)
  packages={'task4_attention_second':types.SimpleNamespace(serving=serving),'flashinfer':types.ModuleType('flashinfer'),'flashinfer.jit':types.SimpleNamespace(mla=mla),'flashinfer.mla':types.ModuleType('flashinfer.mla'),'flashinfer.mla._sparse_mla_sm120':types.SimpleNamespace(_execution=execution)}
  worker=types.SimpleNamespace(model_runner=types.SimpleNamespace(model=None,cudagraph_manager=None),vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(data_parallel_rank=3)))
  saved=runtime._STATE;runtime._STATE=None
  try:
   with patch.object(runtime,'verify',return_value={}),patch.object(runtime,'PATCH',contracts.PATCH.resolve()),patch.object(runtime,'SITE',contracts.SITE.resolve()),patch.dict(sys.modules,packages),patch.dict(os.environ,TASK4_NATIVE_PV='1',TASK4_ATTENTION_NATIVE_LOAD='1',TASK4_ATTENTION_NATIVE_GATE=str(contracts.GATE),TASK4_LAUNCH_GENERATION='generation'):
    s=runtime.install(worker);self.assertFalse(s['qualification_status_ok']);self.assertEqual(s['rank'],3)
    value['module_loaded']=True;value['stats']['factory_calls']=1;self.assertTrue(runtime.status()['qualification_status_ok'])
    mla.gen_sparse_mla_sm120_module=lambda:None;self.assertFalse(runtime.status()['qualification_status_ok'])
  finally:runtime._STATE=saved
 def test_actual_builder_parent_knobs_unchanged_and_factorypath_first(self):
  parent=dict(argv=['python','entry','--worker-extension-cls','nativedbo.worker.NativeDBOWorker','--enable-dbo'],environment=dict(VLLM_DBO_COMM_SMS='0',PYTHONPATH='parent:epdiag:fc1'),provenance={})
  with patch.object(build_config,'receipt',return_value={}),patch.object(build_config,'sha',return_value='own'),patch.object(build_config,'load',return_value=types.SimpleNamespace(build=lambda *a:copy.deepcopy(parent))):v=build_config.build('id',1,2,3,4)
  expected=list(parent['argv']);expected[1]=str(contracts.PACKAGE/'entry.py');expected[3]=contracts.WORKER;self.assertEqual(v['argv'],expected)
  self.assertEqual(v['environment']['PYTHONPATH'].split(':')[:2],[str(contracts.PACKAGE),str(contracts.PATCH.parent)])
  self.assertEqual(v['environment']['TASK4_ATTENTION_NATIVE_GATE'],str(contracts.GATE))
 def test_gate_requires_allrank_loadedactualfactory(self):
  row=dict(rank=2,native_pv=dict(active=True,qualification_status_ok=True,module_loaded=True,factory_identity_intact=True,stats=dict(factory_calls=1),module_name=contracts.MODULE,gate_sha256=contracts.GATE_SHA,rank=2,generation='generation'))
  run_gate.check(row,Path('/results/generation'))
  for key,value in(('module_loaded',False),('factory_identity_intact',False),('gate_sha256','bad'),('rank',1)):
   r=copy.deepcopy(row);r['native_pv'][key]=value
   with self.assertRaises(RuntimeError):run_gate.check(r,Path('/results/generation'))
 def test_source_checker_shadow_and_earlyidentity(self):
  with tempfile.TemporaryDirectory()as tmp:
   roots=[]
   for label in('wrong','right'):
    p=Path(tmp)/label;(p/'task4_attention_second').mkdir(parents=True);(p/'task4_attention_second/__init__.py').write_text('');(p/'task4_attention_second/serving.py').write_text(label);roots.append(p)
   self.assertEqual(config_check.origin('task4_attention_second.serving',roots),(roots[0]/'task4_attention_second/serving.py').resolve())
  text=(HERE/'pvchild/config_compat.py').read_text();self.assertEqual(text.count(contracts.WORKER),1)
  entry=(HERE/'entry.py').read_text();self.assertLess(entry.index('config_compat.install()'),entry.index('from vllm.entrypoints.cli.main'))
 def test_source_parse_no_gpu_or_vllm_imports(self):
  for p in HERE.rglob('*.py'):ast.parse(p.read_text())
  for name in('torch','vllm','cuda','triton','cutlass'):self.assertNotIn(name,sys.modules)
if __name__=='__main__':unittest.main()

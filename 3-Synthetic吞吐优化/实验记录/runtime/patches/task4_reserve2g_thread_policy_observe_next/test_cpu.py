"""Pure CPU composition checks; no Torch/vLLM/CUDA/network imports."""
import ast,importlib.util,pathlib,sys,types,unittest,hashlib
R=pathlib.Path('/home/zoujiarui/aiinfra/task4');P=pathlib.Path(__file__).parent
class Tests(unittest.TestCase):
 def setUp(self):
  self.old=sys.modules.copy();self.calls=[];self.state=dict(pid=41,torch_num_threads=1,calls=[dict(generation='g',torch_num_threads=1)],generation='g')
  reserve=types.ModuleType('task4_transient_reserve_next.extension');calls=self.calls
  class Base:
   def init_worker_extension(self):calls.append('complete-cap128-reserve2g')
   def task4_transient_reserve_status(self):return dict(active=True,extra_reserve_bytes=2147483648)
  reserve.Cap128ReserveWorkerExtension=Base;sys.modules[reserve.__name__]=reserve
  observer=types.ModuleType('task4_thread_policy_observe_next.extension');observer._install_observer=lambda:self.calls.append('startup-observer');observer._status=lambda:dict(self.state);sys.modules[observer.__name__]=observer
  sp=importlib.util.spec_from_file_location('research_composite',P/'extension.py');self.m=importlib.util.module_from_spec(sp);sp.loader.exec_module(self.m);self.worker=self.m.ThreadObservedReserve2gWorkerExtension();self.worker.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(data_parallel_rank=3))
 def tearDown(self):
  for k in list(sys.modules):
   if k not in self.old:del sys.modules[k]
  sys.modules.update(self.old)
 def test_parent_before_observer(self):self.worker.init_worker_extension();self.assertEqual(self.calls,['complete-cap128-reserve2g','startup-observer'])
 def test_reserve_status_inherited(self):self.assertEqual(self.worker.task4_transient_reserve_status()['extra_reserve_bytes'],2147483648)
 def test_runtime_status_rank_identity(self):
  d=self.worker.task4_thread_policy_runtime_status();self.assertEqual(d['data_parallel_rank'],3);self.assertEqual(d['pid'],41);self.assertEqual(d['generation'],'g');self.assertEqual(d['torch_num_threads'],1)
 def test_observer_no_count_setting(self):
  s=(P/'extension.py').read_text();self.assertNotIn('set_num_threads(',s);self.assertNotIn('os.environ[',s)
 def test_source_uses_reserve_parent(self):
  t=ast.parse((P/'extension.py').read_text());cls=next(x for x in t.body if isinstance(x,ast.ClassDef));self.assertEqual(ast.unparse(cls.bases[0]),'Cap128ReserveWorkerExtension')
 def test_method_does_not_duplicate_parent_hooks(self):
  t=ast.parse((P/'extension.py').read_text());cls=next(x for x in t.body if isinstance(x,ast.ClassDef));fn=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='init_worker_extension');self.assertEqual(len(fn.body),2);self.assertEqual(ast.unparse(fn.body[0]),'super().init_worker_extension()');self.assertEqual(ast.unparse(fn.body[1]),'_install_observer()')
 def test_frozen_reserve_parent_exact(self):
  self.assertEqual(hashlib.sha256((R/'runtime/patches/task4_transient_reserve_next/extension.py').read_bytes()).hexdigest(),'ecb50f9f1ac3fc2d26ea9b676861394357245517682b8c64a14a4efb7988655e')
 def test_frozen_observer_exact(self):
  self.assertEqual(hashlib.sha256((R/'runtime/patches/task4_thread_policy_observe_next/extension.py').read_bytes()).hexdigest(),'241348a299b8514b17f555790063c97442612a7d9a844d3872ff92d25124a514')
if __name__=='__main__':unittest.main(verbosity=2)

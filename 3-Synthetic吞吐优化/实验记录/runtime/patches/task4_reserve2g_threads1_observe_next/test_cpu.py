"""CPU-only composition tests; imported dependencies are explicit stubs."""
import importlib.util,pathlib,sys,types,unittest
from unittest import mock
class Tests(unittest.TestCase):
 def load(self):
  calls=[]
  class Parent:
   def init_worker_extension(self):calls.append('reserve-parent')
  parent=types.ModuleType('task4_transient_reserve_next.extension');parent.Cap128ReserveWorkerExtension=Parent
  obs=types.ModuleType('task4_thread_policy_observe_next.extension');obs._install_observer=lambda:calls.append('observer');obs._status=lambda:dict(pid=123,torch_num_threads=1,calls=[{'real_transition':True}],generation='g')
  with mock.patch.dict(sys.modules,{'task4_transient_reserve_next.extension':parent,'task4_thread_policy_observe_next.extension':obs}):
   p=pathlib.Path(__file__).with_name('extension.py');spec=importlib.util.spec_from_file_location('reserve_threads_combo',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  return m,calls,Parent
 def test_inherits_reserve_parent_and_invokes_before_observer(self):
  m,calls,p=self.load();obj=m.ThreadObservedReserve2gWorkerExtension();self.assertIsInstance(obj,p);obj.init_worker_extension();self.assertEqual(calls,['reserve-parent','observer'])
 def test_runtime_status_preserves_observation_and_rank(self):
  m,calls,p=self.load();obj=m.ThreadObservedReserve2gWorkerExtension();obj.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(data_parallel_rank=3));row=obj.task4_thread_policy_runtime_status();self.assertEqual(row,dict(pid=123,torch_num_threads=1,calls=[{'real_transition':True}],generation='g',data_parallel_rank=3));self.assertEqual(calls,[])
 def test_no_torch_or_cuda_import_in_combo(self):
  import ast
  tree=ast.parse(pathlib.Path(__file__).with_name('extension.py').read_text());modules=[n.module for n in ast.walk(tree) if isinstance(n,ast.ImportFrom)];self.assertEqual(modules,['task4_transient_reserve_next.extension','task4_thread_policy_observe_next.extension']);self.assertFalse(any(isinstance(n,ast.Import) for n in ast.walk(tree)))
if __name__=='__main__':unittest.main(verbosity=2)

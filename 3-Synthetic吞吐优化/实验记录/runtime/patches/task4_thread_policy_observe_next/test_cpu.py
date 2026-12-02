"""CPU-only fake-Torch tests. No Torch/CUDA imports."""
import importlib.util,sys,types,unittest,os,pathlib
from unittest import mock
class Tests(unittest.TestCase):
 def setUp(self):
  self.calls=[]
  class Parent:
   def init_worker_extension(parent):self.calls.append('parent')
  self.torch=types.ModuleType('torch');self.torch.get_num_threads=lambda:1
  self.worker=types.ModuleType('vllm.v1.worker.gpu_worker')
  def original():self.calls.append('original');return 'sentinel'
  self.worker.set_torch_threads_for_runtime=original
  parent=types.ModuleType('task4_indexer_cap128_next.extension');parent.Cap128WorkerExtension=Parent
  self.patcher=mock.patch.dict(sys.modules,{'torch':self.torch,'vllm.v1.worker.gpu_worker':self.worker,parent.__name__:parent});self.patcher.start()
  p=pathlib.Path(__file__).with_name('extension.py');sp=importlib.util.spec_from_file_location('observer',p);self.m=importlib.util.module_from_spec(sp);sp.loader.exec_module(self.m)
 def tearDown(self):self.patcher.stop()
 def test_parent_order_and_no_thread_setting(self):
  e=self.m.ThreadObservedCap128WorkerExtension();e.init_worker_extension();self.assertEqual(self.calls,['parent']);self.assertEqual(self.m._STATE['calls'],[])
 def test_delegates_exactly_once_and_preserves_return(self):
  self.m._install_observer();self.assertEqual(self.worker.set_torch_threads_for_runtime(),'sentinel');self.assertEqual(self.calls,['original']);self.assertEqual(len(self.m._STATE['calls']),1)
 def test_actual_count_not_environment_claim(self):
  self.torch.get_num_threads=lambda:8
  with mock.patch.dict(os.environ,{'OMP_NUM_THREADS':'1'}):
   self.m._install_observer();self.worker.set_torch_threads_for_runtime();self.assertEqual(self.m._STATE['calls'][0]['torch_num_threads'],8)
 def test_reference_drift_rejected(self):
  self.m._install_observer();self.worker.set_torch_threads_for_runtime=lambda:None
  with self.assertRaisesRegex(RuntimeError,'reference drift'):self.m._status()
 def test_double_install_rejected(self):
  self.m._install_observer()
  with self.assertRaisesRegex(RuntimeError,'already installed'):self.m._install_observer()
 def test_upstream_exception_propagates(self):
  def failed():raise ValueError('fixture')
  self.worker.set_torch_threads_for_runtime=failed;self.m._install_observer()
  with self.assertRaisesRegex(ValueError,'fixture'):self.worker.set_torch_threads_for_runtime()
  self.assertEqual(self.m._STATE['calls'],[])
if __name__=='__main__':unittest.main(verbosity=2)

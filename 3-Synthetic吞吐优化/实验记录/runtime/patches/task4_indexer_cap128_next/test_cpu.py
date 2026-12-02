"""CPU-only contract tests: real128 row bounds, frozen guards and hook composition."""
import contextlib,importlib,importlib.util,json,os,pathlib,sys,types,unittest
ROOT=pathlib.Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location("candidate_cap",ROOT/"indexer_call_cap.py")
cap=importlib.util.module_from_spec(sp);sp.loader.exec_module(cap)
NS=types.SimpleNamespace

class Tests(unittest.TestCase):
 def setUp(self):
  self.oldenv=dict(os.environ);self.oldmods=sys.modules.copy()
  os.environ.update(TASK4_RUNTIME="1",TASK4_INDEXER_CALL_CAP="1",TASK4_INDEXER_CAP128="1",TASK4_LAUNCH_GENERATION="a"*32)
  self.model=NS(model=cap.OFFICIAL_MODEL,hf_config=NS(model_type="deepseek_v4"),hf_text_config=NS(index_n_heads=64,index_head_dim=128,index_topk=512,index_kpool=1))
  self.cfg=NS(model_config=self.model,parallel_config=NS(decode_context_parallel_size=1,prefill_context_parallel_size=1),attention_config=NS(resolve_indexer_logits_dtype=lambda x:"float32",indexer_kv_dtype="fp8"))
  v=types.ModuleType("vllm");v.__path__=[]
  config=types.ModuleType("vllm.config");config.get_current_vllm_config_or_none=lambda:self.cfg
  platforms=types.ModuleType("vllm.platforms");platforms.current_platform=NS(is_cuda=lambda:True,is_device_capability_family=lambda x:x==120)
  sys.modules.update({"vllm":v,"vllm.config":config,"vllm.platforms":platforms})
  self.modules=[]
  original=lambda width,max_logits_bytes=None:max(1,(512*1024**2 if max_logits_bytes is None else max_logits_bytes)//(4*max(1,width)))
  for name,sha in cap.SOURCE_PINS.items():
   m=types.ModuleType(name);m.__file__="/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/"+name.replace(".","/")+".py"
   m.dense_logits_rows=original;m.envs=NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512)
   sys.modules[name]=m;self.modules.append(m)
  cap._installed=False;cap._original=None;cap._patched=None
 def tearDown(self):
  cap._installed=False;cap._original=None;cap._patched=None
  os.environ.clear();os.environ.update(self.oldenv)
  for k in list(sys.modules):
   if k not in self.oldmods:del sys.modules[k]
  sys.modules.update(self.oldmods)
 def test_all_width_padded_bound(self):
  for width in range(1,327681):
   rows=cap.capped_rows(width);stride=cap.aligned_key_columns(width)
   self.assertLessEqual(((rows+1)//2*2)*stride*4,128*1024**2)
   self.assertGreaterEqual(rows,1)
 def test_explicit_budgets(self):
  for width in (1,255,256,257,8577,65535,131071,262144,327680):
   for req in (64,128,256,512):
    rows=cap.capped_rows(width,req*1024**2)
    self.assertLessEqual(((rows+1)//2*2)*cap.aligned_key_columns(width)*4,min(req,128)*1024**2)
  self.assertEqual(cap.capped_rows(131071),256)
  self.assertEqual(cap.capped_rows(327680),102)
 def test_install_both(self):
  state=cap.install();self.assertEqual(state["cap_bytes"],134217728)
  self.assertIs(self.modules[0].dense_logits_rows,self.modules[1].dense_logits_rows)
  self.assertEqual(self.modules[0].dense_logits_rows(131071),256)
  self.assertTrue(cap.install()["active"])
 def test_old256_override(self):
  old=lambda width,max_logits_bytes=None:max(1,256*1024**2//(4*cap.aligned_key_columns(width)))
  for m in self.modules:m.dense_logits_rows=old
  cap.install();self.assertEqual(self.modules[0].dense_logits_rows(131071),256)
 def test_drift_refused(self):
  cap.install();self.modules[1].dense_logits_rows=lambda x:1
  with self.assertRaisesRegex(RuntimeError,"reference changed"):cap.install()
 def test_unequal_initial_refs_refused(self):
  self.modules[1].dense_logits_rows=lambda x:1
  with self.assertRaisesRegex(RuntimeError,"shared dense_logits_rows"):cap.install()
 def test_source_drift_refused(self):
  self.modules[0].__file__=str(ROOT/"test_cpu.py")
  with self.assertRaisesRegex(RuntimeError,"source pin mismatch"):cap.install()
 def test_keep512(self):
  self.modules[0].envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128
  with self.assertRaisesRegex(RuntimeError,"profiling reserve"):cap.install()
 def test_no_optin(self):
  os.environ["TASK4_INDEXER_CALL_CAP"]="0";self.assertFalse(cap.install()["active"])
 def test_dcp_guard(self):
  self.cfg.parallel_config.decode_context_parallel_size=2
  with self.assertRaisesRegex(RuntimeError,"DCP=1"):cap.install()
 def test_fp32_guard(self):
  self.cfg.attention_config.resolve_indexer_logits_dtype=lambda x:"bfloat16"
  with self.assertRaisesRegex(RuntimeError,"FP32"):cap.install()
 def test_model_guard(self):
  self.model.hf_text_config.index_topk=256
  with self.assertRaisesRegex(RuntimeError,"official indexer shape"):cap.install()
 def test_complete_parent_then_final_status(self):
  events=[]
  class Parent:
   def init_worker_extension(self):events.append("all-original-hooks")
   def task4_indexer_call_cap_status(self):return {"installer":{"cap_bytes":256*1024**2}}
  parent=types.ModuleType("task4_qnorm_inplace_20261121.extension");parent.QnormInplaceWorkerExtension=Parent
  sys.modules[parent.__name__]=parent
  package=types.ModuleType("task4_indexer_cap128_next");package.__path__=[str(ROOT)]
  sys.modules[package.__name__]=package;sys.modules[package.__name__+".indexer_call_cap"]=cap
  spec=importlib.util.spec_from_file_location(package.__name__+".extension",ROOT/"extension.py")
  ext=importlib.util.module_from_spec(spec);spec.loader.exec_module(ext)
  w=ext.Cap128WorkerExtension();w.vllm_config=NS(parallel_config=NS(data_parallel_rank=0,data_parallel_index=0));w.rank=0;w.local_rank=0
  with contextlib.redirect_stderr(__import__("io").StringIO()):w.init_worker_extension()
  self.assertEqual(events,["all-original-hooks"])
  self.assertEqual(w.task4_indexer_call_cap_status()["effective_cap_bytes"],134217728)
  self.modules[1].dense_logits_rows=lambda x:1
  with self.assertRaisesRegex(RuntimeError,"reference changed"):w.task4_indexer_call_cap_status()
if __name__=="__main__":unittest.main(verbosity=2)

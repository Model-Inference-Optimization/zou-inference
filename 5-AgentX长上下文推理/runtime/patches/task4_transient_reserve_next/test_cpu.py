"""CPU only tests for inactive extra-headroom policy. No torch/CUDA import."""
import importlib.util,unittest,types,sys,os,pathlib
R=pathlib.Path("/home/zoujiarui/aiinfra/task4")
SP=pathlib.Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages")
spec=importlib.util.spec_from_file_location("reserve_candidate",pathlib.Path(__file__).with_name("reserve.py"))
reserve=importlib.util.module_from_spec(spec);spec.loader.exec_module(reserve)
N=types.SimpleNamespace
G=1024**3
class Tests(unittest.TestCase):
 def setUp(self):
  self.oldmods=sys.modules.copy();self.env=dict(os.environ);self.calls=[];self.contracts=[]
  os.environ["TASK4_TRANSIENT_RESERVE_GIB"]="2";reserve._STATE=None
  def original(cache,cfg,device,*,init_free_memory,requested_memory):
   self.calls.append(cache.reserved_headroom_bytes)
   # Exact source-budget equation with synthetic resident values.
   cache.torch_memory_limit=20*G+cache.reserved_headroom_bytes
   return (30*G-cache.reserved_headroom_bytes)//(1<<20)
  self.modules=[]
  for name in reserve.PINS:
   m=types.ModuleType(name);m.__file__=str(SP/(name.replace(".","/")+".py"));m.measure_kv_cache_blocks=original
   sys.modules[name]=m;self.modules.append(m)
  cap=types.ModuleType("task4_indexer_cap128_next.indexer_call_cap")
  cap._validate_contract=lambda:self.contracts.append(True)
  sys.modules[cap.__name__]=cap
  self.cache=N(reserved_headroom_bytes=G,torch_memory_limit=0)
  self.cfg=N(cache_config=N(enable_extensible_kv_cache=True))
 def tearDown(self):
  reserve._STATE=None;os.environ.clear();os.environ.update(self.env)
  for k in list(sys.modules):
   if k not in self.oldmods:del sys.modules[k]
  sys.modules.update(self.oldmods)
 def run_sizer(self):
  return self.modules[0].measure_kv_cache_blocks(self.cache,self.cfg,"cuda:0",init_free_memory=90*G,requested_memory=84*G)
 def test_explicit_switch(self):
  os.environ.pop("TASK4_TRANSIENT_RESERVE_GIB")
  with self.assertRaisesRegex(RuntimeError,"Explicit"):reserve.install()
 def test_sources_verified(self):
  self.modules[0].__file__=str(pathlib.Path(__file__))
  with self.assertRaisesRegex(RuntimeError,"source drift"):reserve.install()
 def test_refs_differ(self):
  self.modules[1].measure_kv_cache_blocks=lambda:None
  with self.assertRaisesRegex(RuntimeError,"shared original"):reserve.install()
 def test_contract_called(self):
  reserve.install();self.assertEqual(self.contracts,[True])
 def test_both_refs_extra_and_limit(self):
  reserve.install();self.assertIs(self.modules[0].measure_kv_cache_blocks,self.modules[1].measure_kv_cache_blocks)
  b=self.run_sizer();self.assertEqual(self.cache.reserved_headroom_bytes,3*G)
  self.assertEqual(self.calls,[3*G]);self.assertEqual(self.cache.torch_memory_limit,23*G)
  self.assertEqual(b,27*1024);self.assertEqual(reserve.status()["calls"][0]["extra_reserve_bytes"],2*G)
 def test_idempotent_per_cache(self):
  reserve.install();self.run_sizer();self.run_sizer()
  self.assertEqual(self.cache.reserved_headroom_bytes,3*G);self.assertEqual(self.calls,[3*G,3*G])
 def test_reserved_change_refused(self):
  reserve.install();self.run_sizer();self.cache.reserved_headroom_bytes+=1
  with self.assertRaisesRegex(RuntimeError,"headroom changed"):self.run_sizer()
 def test_binding_drift_refused(self):
  reserve.install();self.modules[1].measure_kv_cache_blocks=lambda:0
  with self.assertRaisesRegex(RuntimeError,"reference drift"):reserve.install()
 def test_non_extensible_refused(self):
  reserve.install();self.cfg.cache_config.enable_extensible_kv_cache=False
  with self.assertRaisesRegex(RuntimeError,"extensible KV"):self.run_sizer()
 def test_analytical_real_source_kv_reduction(self):
  # Source function is pure arithmetic. Execute its AST only; avoid torch import.
  import ast
  path=SP/"vllm/v1/worker/extensible_kv_cache.py";tree=ast.parse(path.read_text())
  fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=="measure_kv_cache_bytes")
  ns={"KV_CACHE_MARGIN_FLOOR_BYTES":G,"KV_CACHE_MARGIN_FRACTION":.75};exec(compile(ast.Module(body=[fn],type_ignores=[]),str(path),"exec"),ns)
  f=ns["measure_kv_cache_bytes"];args=dict(init_free_memory=93*G,free_memory=39*G,committed_bytes=0,requested_memory=84*G)
  a=f(**args,transient_peak_bytes=2*G);b=f(**args,transient_peak_bytes=4*G)
  self.assertEqual(a-b,2*G)
  # Sizing deducts two GiB more KV; unchanged non-torch reserve then allows two GiB more torch.
  self.assertEqual((39*G-b-G//2)-(39*G-a-G//2),2*G)
if __name__=="__main__":unittest.main(verbosity=2)

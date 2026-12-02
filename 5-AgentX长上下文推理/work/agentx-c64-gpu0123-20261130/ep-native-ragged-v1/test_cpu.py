from __future__ import annotations
import ast,copy,dataclasses,enum,hashlib,importlib.util,json,sys,types,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from raggeddbo import runtime,policy,contracts
HERE=Path(__file__).resolve().parent

class Mode(enum.IntEnum):NONE=0;FULL=2
@dataclasses.dataclass(frozen=True)
class Desc:
 cg_mode:Mode
 num_tokens:int
 num_reqs:int
 uniform_token_count:int|None=None
 max_query_len:int|None=None
 num_active_loras:int=0
 num_ubatches:int=1
class T:
 def __init__(self,x):self.x=np.asarray(x,dtype=np.int32)
 def __getitem__(self,k):return T(self.x[k])
 def __setitem__(self,k,v):self.x[k]=v.x if isinstance(v,T)else v
 def __eq__(self,v):return self.x==(v.x if isinstance(v,T)else v)
 def __ne__(self,v):return self.x!=(v.x if isinstance(v,T)else v)
 def __int__(self):return int(self.x)
 def __bool__(self):return bool(self.x)
 def item(self):return self.x.item()
 def clone(self):return T(self.x.copy())
 def copy_(self,y):self.x[:]=y.x;return self
 def min(self):return T(self.x.min())
 def max(self):return T(self.x.max())
 def tolist(self):return self.x.tolist()
class Torch:
 int32='int32'
 @staticmethod
 def zeros(*shape,**kwargs):return T(np.zeros(shape,dtype=np.int32))
 @staticmethod
 def all(v):return T(np.all(v))
 @staticmethod
 def full_like(v,n):return T(np.full_like(v.x,n))
 @staticmethod
 def tensor(v,**kwargs):return T(v)

class Manager:
 def dispatch(self,num_reqs,num_tokens,uniform_token_count=None,**kw):
  pure=kw.get('max_query_len')is not None or uniform_token_count is not None
  return Desc(Mode.FULL if pure else Mode.NONE,num_tokens,num_reqs,uniform_token_count,kw.get('max_query_len'),num_ubatches=kw.get('num_ubatches',1))

def execute(source,names,ns):
 tree=ast.parse(source);selected=[copy.deepcopy(n)for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))and n.name in names]
 assert len(selected)==len(names)
 mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*selected],type_ignores=[])
 exec(compile(ast.fix_missing_locations(mod),'exact-native-cpu-ast','exec'),ns)

def fixture():
 source=(HERE/'source-evidence/dp_utils.py').read_text()
 ns=dict(__name__=__name__,dataclass=dataclasses.dataclass,replace=dataclasses.replace,torch=Torch,CUDAGraphMode=Mode,BatchExecutionDescriptor=Desc,
  should_skip_dp_coordination=lambda:False,get_num_ubatches=lambda cfg:cfg.num_ubatches,
  check_ubatch_thresholds=lambda cfg,n,uniform_decode:n>=256)
 execute(source,{'DPSyncState','sync_cudagraph_and_dp_padding','dispatch_cg_and_sync_dp'},ns)
 @dataclasses.dataclass(frozen=True)
 class RaggedSync(ns['DPSyncState']):task4_lane_counts:tuple=()
 native=ns['sync_cudagraph_and_dp_padding'];ns['sync_cudagraph_and_dp_padding']=runtime.compiled_sync(ns,RaggedSync,source)
 cfg=NS(enable_fault_tolerance=False,use_ubatching=True,num_ubatches=2,dbo_prefill_token_threshold=256,dbo_decode_token_threshold=256)
 return ns,cfg,RaggedSync,native

def install_matrix(ns,counts,allow=None):
 allow=allow or [1]*4
 matrix=np.zeros((7,4),dtype=np.int32)
 for rank,n in enumerate(counts):
  q=6 if max(counts)<=192 and n else 0
  matrix[:,rank]=[n,Mode.FULL.value if q else Mode.NONE.value,q,q or -1,allow[rank],min(32,n),0]
 calls=[]
 def reduce(t):calls.append(1);t.x[:]=matrix
 ns['get_dp_group']=lambda:NS(cpu_all_reduce_=reduce)
 return calls,matrix

class RaggedCPU(unittest.TestCase):
 def test_k5_policy_only_tested_profile_delta(self):
  src=(HERE/'source-evidence/old_ragged_policy.py').read_text()
  expected=src.replace('max(counts)<=160','max(counts)<=192').replace('Native K4 verification has at most 32*5 rows.','Native K5 verification has at most 32*6 rows.')
  self.assertEqual((HERE/'raggeddbo/policy.py').read_text(),expected)
  k5=(HERE/'source-evidence/k5_profile.py').read_text();self.assertIn("('max(counts)<=160','max(counts)<=192',1)",k5)
  self.assertFalse(policy.plan((192,191,190,189),2).enabled)
  self.assertTrue(policy.plan((193,191,190,189),2).enabled)
 def test_actual_sync_allranks_and_fallback_one_original_collective(self):
  ns,cfg,Sync,native=fixture();manager=Manager()
  vectors=[(8576,8576,8576,8576),(128,4097,8576,257),(6,6,8576,6),(2,193,2,2),(3,5,7,193),(1,160,160,8576),(0,128,1140,4212),(0,0,0,0),(192,191,190,189),(32,32,32,32)]
  for counts in vectors:
   calls,matrix=install_matrix(ns,counts);expected=policy.plan(counts,2)
   for rank,n in enumerate(counts):
    q=int(matrix[2,rank])or None;desc=manager.dispatch(min(32,n),n,q,max_query_len=q)
    d,s=ns['sync_cudagraph_and_dp_padding'](manager,desc,n,min(32,n),q,4,rank,max_query_len=q,parallel_config=cfg,allow_ubatching=True,uniform_decode=q==6)
    if expected.enabled:
     self.assertEqual((d.cg_mode,d.num_tokens,d.num_ubatches),(Mode.NONE,n,2));self.assertEqual(tuple(s.num_tokens_across_dp.tolist()),counts);self.assertEqual(s.task4_lane_counts,expected.lanes)
    else:self.assertFalse(isinstance(s,Sync))
   self.assertEqual(len(calls),4)
  calls,matrix=install_matrix(ns,(8576,8576,8576,8576),[1,0,1,1])
  for rank in range(4):
   d,s=ns['sync_cudagraph_and_dp_padding'](manager,Desc(Mode.NONE,8576,32),8576,32,None,4,rank,parallel_config=cfg,allow_ubatching=rank!=1)
   self.assertEqual(d.num_ubatches,1)
 def test_full192_decode_fallback_matches_original(self):
  ns,cfg,Sync,native=fixture();counts=(192,186,180,174);calls,matrix=install_matrix(ns,counts);manager=Manager()
  for rank,n in enumerate(counts):
   kwargs=dict(max_query_len=6,parallel_config=cfg,allow_ubatching=True,uniform_decode=True)
   a=ns['sync_cudagraph_and_dp_padding'](manager,Desc(Mode.FULL,n,32,6,6),n,32,6,4,rank,**kwargs)
   b=native(manager,Desc(Mode.FULL,n,32,6,6),n,32,6,4,rank,**kwargs)
   self.assertEqual(a[0],b[0]);self.assertEqual(a[1].num_tokens_across_dp.tolist(),b[1].num_tokens_across_dp.tolist());self.assertFalse(a[1].eager)
 def test_native_slices_cover_real_tokens_and_contexts_use_actualcounts(self):
  ns,cfg,Sync,_=fixture();ns.update(np=np)
  execute((HERE/'source-evidence/worker_ubatch_utils.py').read_text(),{'UBatchSlice','_pad_out_ubatch_slices','maybe_create_ubatch_slices'},ns)
  execute((HERE/'source-evidence/gpu_ubatch_utils.py').read_text(),{'create_ubatch_slices'},ns)
  for counts in [(128,4097,8576,257),(6,6,8576,6),(2,193,2,2),(3,5,7,193),(8576,8576,8576,8576)]:
   p=policy.plan(counts,2)
   for rank,n in enumerate(counts):
    nreq=min(32,n);lens=np.ones(nreq,dtype=np.int32);lens[0]+=n-nreq
    batch=NS(num_tokens_after_padding=n,num_tokens=n,num_scheduled_tokens=lens,num_reqs=nreq,num_reqs_after_padding=nreq)
    slices=ns['create_ubatch_slices'](batch,2,None)
    self.assertEqual([s.num_tokens for s in slices],[lane[rank]for lane in p.lanes])
    actual=[i for s in slices for i in range(s.token_slice.start,s.token_slice.stop)];self.assertEqual(actual,list(range(n)))
    captured=[]
    class Metadata:
     @staticmethod
     def make(c,local,across):captured.append((local,across.tolist()));return NS(local=local,counts=across.tolist())
    cns=dict(torch=Torch,DPMetadata=Metadata,CUDAGraphMode=Mode,create_forward_context=lambda *a,**kw:kw)
    wrapped=runtime.make_contexts(lambda *a:'native',cns,lambda:rank)
    owner=NS(_task4_ragged_lane_counts=p.lanes,parallel_config=cfg,vllm_config=NS())
    result=wrapped(owner,slices,[{},{}],[{},{}],[None,None])
    self.assertEqual([v[1]for v in captured],[list(lane)for lane in p.lanes]);self.assertEqual(len(result),2)
    owner._task4_ragged_lane_counts=None;self.assertEqual(wrapped(owner,[],[],[],[]),'native')
 def test_prepare_wraps_exact_aligned_once_and_restores_exception(self):
  ns,cfg,Sync,_=fixture();counts=policy.plan((128,4097,8576,257),2).lanes
  calls=[]
  def native(self,*args):calls.append((self._task4_ragged_lane_counts,args));return 'prepared-aligned'
  wrapped=runtime.make_prepare(native);owner=NS();batch=NS(num_tokens_after_padding=128,num_tokens=128);desc=Desc(Mode.NONE,128,1,num_ubatches=2);sync=NS(task4_lane_counts=counts)
  self.assertEqual(wrapped(owner,batch,'blocks','slots',desc,sync),'prepared-aligned');self.assertEqual(len(calls),1);self.assertEqual(calls[0][0],counts);self.assertIsNone(owner._task4_ragged_lane_counts)
  def fail(self,*args):self.assertion=True;raise ValueError('injected')
  with self.assertRaisesRegex(ValueError,'injected'):runtime.make_prepare(fail)(owner,batch,'blocks','slots',desc,sync)
  self.assertIsNone(owner._task4_ragged_lane_counts)
  with self.assertRaisesRegex(RuntimeError,'no interrank padding'):wrapped(owner,NS(num_tokens_after_padding=129,num_tokens=128),'b','s',desc,sync)
 def test_draft_reuse_keeps_original_collectivefree_uniform_path(self):
  ns,cfg,Sync,_=fixture();calls,matrix=install_matrix(ns,(128,4097,8576,257));manager=Manager()
  for rank,n in enumerate((128,4097,8576,257)):
   d,s=ns['dispatch_cg_and_sync_dp'](manager,1,n,None,4,rank,parallel_config=cfg,allow_ubatching=True)
   self.assertEqual(d.num_ubatches,2);before=len(calls)
   draft=dataclasses.replace(s,num_tokens_across_dp=Torch.full_like(s.num_tokens_across_dp,6),uniform_token_count=6,max_query_len=6,eager=False)
   result,reuse=ns['dispatch_cg_and_sync_dp'](manager,1,6,6,4,rank,max_query_len=6,dp_sync_state=draft)
   self.assertEqual(len(calls),before);self.assertEqual(result.num_ubatches,1);self.assertEqual(result.cg_mode,Mode.FULL)
 def test_install_composes_outside_existing_aligned_and_retains_launch(self):
  s=(HERE/'raggeddbo/runtime.py').read_text();self.assertIn("prepared=make_prepare(cls.prepare)",s);self.assertNotIn('aligned.install()',s);self.assertNotIn('cls.begin_capturable_run=',s)
  self.assertIn("original_contexts=cls._make_forward_contexts",s);self.assertIn("aligned._INSTALLED",s);self.assertIn('No other DP sync wrapper',s)
  tree=runtime.transformed_node((HERE/'source-evidence/dp_utils.py').read_text());calls=[n.func.attr for n in ast.walk(tree)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)]
  self.assertEqual(calls.count('cpu_all_reduce_'),1);self.assertNotIn('item',ast.unparse(ast.parse(runtime.BRANCH)))
 def test_worker_source_uses_parent_before_runtime_and_exact_locks(self):
  s=(HERE/'raggeddbo/worker.py').read_text();self.assertLess(s.index('super().init_worker_extension()'),s.index('runtime.install(self)'));self.assertIn("p.worker_extension_cls=WORKER",s)
  self.assertEqual(hashlib.sha256(Path('/tmp/agentx2000-native-dbo-v5/manifest.json').read_bytes()).hexdigest(),contracts.PARENT_SHA)
  launch=(HERE/'launch.py').read_text();self.assertIn("TASK4_NATIVE_RAGGED_SHA256",launch);self.assertNotIn('stop_processes=True',launch)
 def test_early_config_worker_and_source_only_namespace(self):
  import config_check,tempfile
  raw=(HERE/'raggeddbo/config_compat.py').read_text();self.assertIn('self.parallel_config.worker_extension_cls == "raggeddbo.worker.RaggedDBOWorker"',raw)
  self.assertNotIn('worker_extension_cls == "nativedbo.worker.NativeDBOWorker"',raw)
  with tempfile.TemporaryDirectory()as tmp:
   roots=[]
   for label in ('wrong','native'):
    root=Path(tmp)/label;(root/'epdiag').mkdir(parents=True);(root/'epdiag/__init__.py').write_text('');(root/'epdiag/integration.py').write_text(label);roots.append(root)
   self.assertEqual(config_check.origin('epdiag.integration',roots),(roots[0]/'epdiag/integration.py').resolve())
   self.assertEqual(config_check.origin('epdiag.integration',roots[::-1]),(roots[1]/'epdiag/integration.py').resolve())
  self.assertIn("actual_VllmConfig_instantiated=False",(HERE/'config_check.py').read_text())

 def test_controller_fixed_submit_bothlanes_and_defaultinert(self):
  s=(HERE/'run_gate.py').read_text();self.assertIn('pool.submit(submit,item)',s);self.assertNotIn('pool.submit(item)',s)
  for text in('for rank in range(4)','for lane in range(2)','capped_calls','prepared_ragged_steps','relative_l2_max=.03','cosine_min=.999','long_output1024_qualified=False'):self.assertIn(text,s)
 def test_parse_and_no_GPU_runtime_import(self):
  for p in HERE.rglob('*.py'):ast.parse(p.read_text())
  for module in('torch','vllm','cuda','cutlass','triton'):self.assertNotIn(module,sys.modules)

if __name__=='__main__':unittest.main()

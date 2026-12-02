from __future__ import annotations
import ast,copy,hashlib,json,sys,types,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from prefilltiled import runtime,contracts
import gate,build_config
HERE=Path(__file__).resolve().parent
BASE=Path('/tmp/agentx2000-native-dbo-v5');DECODE=Path('/tmp/agentx2000-native-dbo-tiled-v4')
def constants():return {n.targets[0].id:ast.literal_eval(n.value)for n in ast.parse((DECODE/'tileddecode/runtime.py').read_text()).body if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)and n.targets[0].id in('OLD','NEW')}
class Tensor:
 def __init__(self,array):self.array=array;self.shape=array.shape;self.device='cuda0';self.dtype='fp32'
 def __getitem__(self,key):return Tensor(self.array[key])
 def view(self,*shape):
  assert self.array.flags.c_contiguous
  return Tensor(self.array.reshape(shape))
 def stride(self,dim):return self.array.strides[dim]//self.array.itemsize
class Aggregate:
 def __init__(self):self.calls=[]
 def __getitem__(self,grid):return lambda *a,**k:self.calls.append((grid,a,k))
def slots(rows=8):
 return [dict(cutoff=Tensor(np.empty((rows,),np.float32)),meta=Tensor(np.empty((rows,4),np.int32)),count_arena=Tensor(np.empty((rows*64*3,),np.int32)),temp=Tensor(np.empty((rows,512),np.int32)),status=Tensor(np.empty((rows,4),np.int32)))for _ in range(8)]
class PrefillCPU(unittest.TestCase):
 def test_exact_reversible_prefill_change_preserves_decode_nativeonce(self):
  raw=(BASE/'nativedbo/selectors.py').read_text();c=constants();tree=runtime.install_ast(raw,c['OLD'],c['NEW'],True)
  for name,native,repair in [('prefill','native_prefill','_tiled_prefill_repair'),('decode','native_decode','_tiled_decode_repair')]:
   fn=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name==name)
   calls=[n.func.id for n in ast.walk(fn)if isinstance(n,ast.Call)and isinstance(n.func,ast.Name)]
   self.assertEqual(calls.count(native),1);self.assertEqual(calls.count(repair),1);self.assertNotIn('repair',calls)
  with self.assertRaisesRegex(RuntimeError,'Exact one'):runtime.install_ast(raw.replace(runtime.OLD,'drift'),c['OLD'],c['NEW'],True)
 def test_existing_decode_code_verified_semantically(self):
  raw=(BASE/'nativedbo/selectors.py').read_text();c=constants();ns={};exec(compile(runtime.install_ast(raw,c['OLD'],c['NEW'],False),'one','exec'),ns)
  other={};exec(compile(runtime.install_ast(raw,c['OLD'],c['NEW'],False),'two','exec'),other)
  self.assertEqual(runtime.code_key(ns['install'].__code__),runtime.code_key(other['install'].__code__))
  changed=raw.replace("'prefill '+type(error)","'changed '+type(error)");bad={};exec(compile(runtime.install_ast(changed,c['OLD'],c['NEW'],False),'three','exec'),bad)
  self.assertNotEqual(runtime.code_key(ns['install'].__code__),runtime.code_key(bad['install'].__code__))
 def test_flat_actualtile_views_are_contiguous_and_bound(self):
  s=slots(32)[0]
  for rows in(0,1,8,32):
   for width in(1,513,1025,4097,32769,65535,65536):
    b,status=runtime.views(s,rows,width);n=(width+1023)//1024
    self.assertEqual(b[2].shape,(rows,n,3));self.assertTrue(b[2].array.flags.c_contiguous);self.assertTrue(status.array.flags.c_contiguous)
    self.assertEqual(b[2].array.nbytes,rows*n*3*4);self.assertLessEqual(rows*n*3,32*64*3)
 def test_actual_prefill_wrapper_nativeonce_then_exact_callback_args(self):
  c=constants();raw=(BASE/'nativedbo/selectors.py').read_text();events=[]
  logits=Tensor(np.empty((8,4097),np.float32));output=object();starts=object();ends=object()
  def native(*args):events.append(('native',args));return 'original-value'
  ns=dict(require=contracts.require,native_prefill=native,_tiled_prefill_repair=lambda *a:events.append(('callback',a)),failures=[])
  exec(compile(gate.native_wrapper_source(raw,c['OLD'],c['NEW']),'actual-native','exec'),ns)
  value=ns['prefill'](logits,starts,ends,output,8,4097,1,512)
  self.assertEqual(value,'original-value');self.assertEqual([v[0]for v in events],['native','callback']);self.assertEqual(events[1][1],(logits,starts,ends,output))
 def test_repair_uses_flatview_noallocate_and_preserves_parent_status(self):
  own=dict(slots=slots(),sticky=[object()for _ in range(8)],streams={},failures=[],max_rows=8);parent=dict(sticky=[object()for _ in range(8)],streams={});agg=Aggregate();seen=[]
  torch=NS(cuda=NS(current_stream=lambda d:NS(cuda_stream=333)));triton=NS(next_power_of_2=lambda n:1<<(n-1).bit_length())
  def kernel(logits,starts,ends,out,status,buffers):seen.append((status,buffers));return out
  repair=runtime.make_repair(own,NS(repair=kernel),torch,triton,agg,lambda:parent)
  logits=Tensor(np.empty((8,4097),np.float32));out=object();self.assertIs(repair(logits,object(),object(),out),out)
  self.assertEqual(seen[0][1][2].shape,(8,5,3));self.assertEqual(len(agg.calls),2);self.assertIs(agg.calls[0][1][1],own['sticky'][0]);self.assertIs(agg.calls[1][1][1],parent['sticky'][0]);self.assertEqual(parent['streams'],{333:0})
  tree=ast.parse((HERE/'prefilltiled/runtime.py').read_text());fn=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='repair')
  for n in ast.walk(fn):
   if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute):self.assertNotIn(n.func.attr,{'empty','zeros','full','allocate','cpu','item','tolist','synchronize'})
 def test_composition35receipt_rejects_missing_controls(self):
  data=dict(passed=True,complete=True,formal_eligible=False,service_modified=False,physical_gpus=[0],kernel_sha256=contracts.KERNEL_SHA,runtime_sha256='actual',private_graphs_changed_widths=True,
   cases=[dict(kind='normal',width=w,mode=m,passed=True,native_once=True,exact_parent=True,exact_oracle=True,guards=True,poison=True,repeats=3)for w in gate.WIDTHS for m in gate.MODES]+[dict(kind='stale_short',extent=n,start=s,passed=True)for n,s in((0,0),(1,0),(1,17),(511,7))]+[dict(kind='private_graph',passed=True)])
  with patch.object(contracts,'sha',return_value='actual'):
   self.assertTrue(contracts.validate_composition(data))
   for change in('missing','oracle','graph','runtime'):
    value=copy.deepcopy(data)
    if change=='missing':value['cases'].pop()
    if change=='oracle':value['cases'][0]['exact_oracle']=False
    if change=='graph':value['private_graphs_changed_widths']=False
    if change=='runtime':value['runtime_sha256']='wrong'
    with self.assertRaises(RuntimeError):contracts.validate_composition(value)
 def test_install_worker_order_singleparent_and_threeboundaries(self):
  s=(HERE/'prefilltiled/worker.py').read_text();self.assertLess(s.index('decode.install_before_parent(self)'),s.index('prefill.install_after_decode(self)'));self.assertLess(s.index('prefill.install_after_decode(self)'),s.index('super().init_worker_extension()'));self.assertLess(s.index('super().init_worker_extension()'),s.index('ragged.install(self)'))
  self.assertEqual(s.count('super().init_worker_extension()'),1)
  for item in('super().task4_native_dbo_begin_validation()','decode.begin_validation()','prefill.begin_validation()'):self.assertEqual(s.count(item),1)
 def test_runtime_does_not_change_primitive_or_parent_sources(self):
  self.assertEqual(hashlib.sha256(Path('/tmp/agentx2000-selector-tiled-v2/kernel.py').read_bytes()).hexdigest(),contracts.KERNEL_SHA)
  self.assertEqual(hashlib.sha256(Path('/tmp/agentx2000-native-ragged-tiled-v1/manifest.json').read_bytes()).hexdigest(),contracts.PARENT_SHA)
 def test_actual_parent_builder_import_from_standalone_child_path(self):
  import importlib.util,tempfile
  parent=Path('/tmp/agentx2000-native-ragged-tiled-v1');prior=list(sys.path)
  prior_module=sys.modules.get('raggedtiled.contracts');prior_package=sys.modules.get('raggedtiled')
  try:
   for name in ('raggedtiled.contracts','raggedtiled'):sys.modules.pop(name,None)
   sys.path[:]=[x for x in prior if 'agentx2000-native-ragged-tiled-v1'not in x]
   with patch.object(build_config,'PARENT',parent),patch.object(build_config,'composition_receipt',return_value=dict(path='actualreceipt',sha256='gate')),patch.object(build_config,'sha',return_value='actualown'):
    actual_load=build_config.load
    def load(name,path):
     module=actual_load(name,path)
     self.assertEqual(Path(module.__file__).resolve(),(parent/'build_config.py').resolve())
     module.tiled_receipt=lambda path:dict(path='decode',sha256='decodesha')
     module.sha=lambda path:'parentmanifest'
     native=types.SimpleNamespace(build=lambda *args:dict(argv=['python','entry','--worker-extension-cls','nativedbo.worker.NativeDBOWorker'],environment={'VLLM_DBO_COMM_SMS':'0','PYTHONPATH':'native'},provenance={}))
     module.load=lambda *args:native
     return module
    with patch.object(build_config,'load',side_effect=load):
     result=build_config.build('run','a','b','c','d','e','f')
   self.assertEqual(result['argv'][result['argv'].index('--worker-extension-cls')+1],contracts.WORKER)
   self.assertEqual(sys.path,[x for x in prior if 'agentx2000-native-ragged-tiled-v1'not in x])
  finally:
   sys.path[:]=prior
   for name in ('raggedtiled.contracts','raggedtiled'):sys.modules.pop(name,None)
   if prior_module is not None:sys.modules['raggedtiled.contracts']=prior_module
   if prior_package is not None:sys.modules['raggedtiled']=prior_package
 def test_actual_parent_controller_import_with_scoped_path(self):
  import importlib.util
  parent=Path('/tmp/agentx2000-native-ragged-tiled-v1');raw=(parent/'run_gate.py').read_text();prior=list(sys.path)
  names=('raggedtiled.contracts','raggedtiled');saved={n:sys.modules.get(n)for n in names}
  try:
   for name in names:sys.modules.pop(name,None)
   sys.path[:0]=[str(parent)]
   module=types.ModuleType('_actual_combined_gate_cpu');module.__file__=str(parent/'run_gate.py')
   exec(compile(raw,module.__file__,'exec'),module.__dict__)
   self.assertTrue(callable(module.run));self.assertEqual(module.WORKER,'raggedtiled.worker.RaggedTiledWorker')
  finally:
   sys.path[:]=prior
   for name in names:
    sys.modules.pop(name,None)
    if saved[name]is not None:sys.modules[name]=saved[name]
  import run_gate
  source=Path(run_gate.__file__).read_text();self.assertIn("sys.path[:0]=list(map(str,(PARENT,RAGGED,TILED,BASE)))",source);self.assertIn('finally:sys.path[:]=prior',source)

 def test_gate_is_defaultinert_and_native_composition_graph_scope(self):
  s=(HERE/'gate.py').read_text();self.assertIn('native_wrapper_source(raw',s);self.assertIn('kernel.repair',s);self.assertIn('graph.replay()',s);self.assertIn('starts.fill_',s);self.assertIn('ends.fill_',s);self.assertIn('private_graphs_changed_widths',s)
  self.assertEqual(len(gate.WIDTHS)*len(gate.MODES)+4+1,35)
 def test_gate_uses_registered_op_and_actual_loaded_extension_names(self):
  raw=(HERE/'gate.py').read_text();self.assertIn("callable(torch.ops._C.top_k_per_row_prefill)",raw)
  self.assertIn("name.startswith('vllm._C')",raw);self.assertNotIn("sys.modules.get('vllm._C')",raw)
 def test_allparse_and_noGPUimports(self):
  for p in HERE.rglob('*.py'):ast.parse(p.read_text())
  for name in('torch','vllm','cuda','cutlass','triton'):self.assertNotIn(name,sys.modules)
if __name__=='__main__':unittest.main()

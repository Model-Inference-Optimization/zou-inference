from pathlib import Path
import ast,hashlib,json,functools
HERE=Path(__file__).resolve().parent
RESOLVERS={}
COUNTERS={}
def verify():
 m=json.loads((HERE/'generated.json').read_text())
 for path,h in m['sources'].items():
  assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==h,path
 for path,h in m['generated'].items():
  assert hashlib.sha256((HERE/path).read_bytes()).hexdigest()==h,path
 return m
def make_resolver(original,chunk):
 if chunk not in (2,4):raise ValueError('chunk2or4 only')
 from packed_fp8_transport_research.fused import packet_impl
 if original is not packet_impl._get_dynamic_kernel:raise RuntimeError('Unexpected resolver identity')
 m=verify();digest=hashlib.sha256(json.dumps(m,sort_keys=True).encode()).hexdigest()
 import importlib
 cls=importlib.import_module('c64_task_chunk.silu'+str(chunk)).MoEDynamicKernelSilu
 ns=dict(original.__globals__);ns['Task3MappedSilu']=cls;ns['_DYNAMIC_KERNEL_CACHE']={}
 from b12x._lib.compiler import KernelCompileSpec
 compile_parent=ns['b12x_compile']
 def compile_candidate(func,*args,**kwargs):
  spec=kwargs.get('compile_spec');assert spec is not None
  kwargs['compile_spec']=KernelCompileSpec.from_key('syn.c64.task_slice_chunk',1,(chunk,digest,spec.json_key))
  return compile_parent(func,*args,**kwargs)
 ns['b12x_compile']=compile_candidate
 tree=ast.parse(Path(packet_impl.__file__).read_text());node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_get_dynamic_kernel')
 exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(HERE/f'resolver{chunk}.py'),'exec'),ns)
 selected=ns['_get_dynamic_kernel']
 @functools.wraps(original)
 def choose(E,m,k,n,topk,max_rows,**kwargs):
  yes=((E,k,n,topk)==(64,4096,2048,6) and m in (256,320) and kwargs.get('planned_num_tokens')==m and kwargs.get('planned_tile_m')==16 and kwargs.get('quant_mode')=='w4a8_mx' and kwargs.get('activation')=='silu' and kwargs.get('w4a8_repacked') is True and not any(kwargs.get(s) for s in ['deterministic_output','external_route_plan','direct_routing','nvfp4_materialize_intermediate','w4a8_n64_repacked','share_input_across_experts','trellis_bits']))
  if yes:
   COUNTERS[chunk]=COUNTERS.get(chunk,0)+1
   return selected(E,m,k,n,topk,max_rows,**kwargs)
  return original(E,m,k,n,topk,max_rows,**kwargs)
 choose._syn_task_chunk=chunk
 return choose

"""Execute actual FC1+FC2 installers with CPU stand-ins; fixtures are NOT GPU evidence."""
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import ast,copy,functools,hashlib,importlib,inspect,json,os,sys
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2];PATCHES=ROOT.parent
sys.path.insert(0,str(PATCHES))
# Load installers before stubbing dependency packages. Both imports are stdlib-only.
from task4_fc2_serving_next import integration as fc2
from task4_fc1_schedule import integration as fc1
manifest,base=fc2.verify_sources();fc1_manifest=json.loads((PATCHES/'task4_fc1_schedule/manifest.json').read_text())
checks=[]
def check(name,value):
 assert value,name;checks.append(name)
def module(name,file):
 m=ModuleType(name);m.__file__=str(file);m.__path__=[];sys.modules[name]=m
 parent,_,leaf=name.rpartition('.')
 if parent in sys.modules:setattr(sys.modules[parent],leaf,m)
 return m
site=Path(base['source']).parents[4]
root_b12x=site/'b12x'
for name in ['b12x','b12x._lib','b12x.moe','b12x.moe._shared','b12x.moe._shared.kernels','b12x.moe.fused_moe']:
 module(name,root_b12x/(name.replace('b12x.','').replace('.','/')+'/__init__.py'))
# Correct package root is the actual source's b12x ancestor.
root_b12x=Path(base['source']).parents[3];sys.modules['b12x'].__file__=str(root_b12x/'__init__.py')
class FC1Parent:pass
class FC1Candidate(FC1Parent):
 def __init__(self):self.source_tile_m=64;self.tile_m=64;self.stages=2
class FC2Parent:
 def __init__(self,*,source_tile_m=128,deterministic_output=False,trellis_bits=None,trellis_direct_lut=False,n64_repacked=False,n64_tail=False,direct_routes=False):
  self.source_tile_m=source_tile_m;self.tile_m=16 if source_tile_m in [1,16]else 64;self.stages=4 if direct_routes else 2;self.deterministic_output=deterministic_output
class FC2Candidate(FC2Parent):pass
FC2Parent.__module__='b12x.moe._shared.kernels.w4a8_phase2'
# CPU data types, never torch/CUDA modules.
cutlass=module('cutlass',ROOT/'cpu-fixture-cutlass.py');cutlass.Float32=object();cutlass.BFloat16=object()
phase1=module('b12x.moe._shared.kernels.w4a8_phase1',root_b12x/'moe/_shared/kernels/w4a8_phase1.py')
phase2=module('b12x.moe._shared.kernels.w4a8_phase2',base['source'])
dynamic=module('b12x.moe._shared.kernels.dynamic',root_b12x/'moe/_shared/kernels/dynamic.py')
for name in ['packed_fp8_transport_research','packed_fp8_transport_research.fused','moe_fp8_packet_regquant_20261114']:
 module(name,PATCHES/name.replace('.','/')/'__init__.py')
packet_dynamic=module('packed_fp8_transport_research.fused.packet_dynamic',PATCHES/'packed_fp8_transport_research/fused/packet_dynamic.py')
packet_impl=module('packed_fp8_transport_research.fused.packet_impl',PATCHES/'packed_fp8_transport_research/fused/packet_impl.py')
reg_dynamic=module('moe_fp8_packet_regquant_20261114.packet_dynamic',PATCHES/'moe_fp8_packet_regquant_20261114/packet_dynamic.py')
reg_impl=module('moe_fp8_packet_regquant_20261114.packet_impl',PATCHES/'moe_fp8_packet_regquant_20261114/packet_impl.py')
# Compile the exact source class with an inert @jit that has the installed
# decorator's documented functools.wraps behavior. Never call the JIT body.
class InertCute:
 @staticmethod
 def jit(func):
  @functools.wraps(func)
  def decorated(*args,**kwargs):raise AssertionError('GPU JIT body must never execute')
  return decorated

def actual_launcher(name,path):
 source=Path(path).read_text();tree=ast.parse(source)
 node=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='_DynamicMoEW4A8Launch')
 result=module(name,path);result.cute=InertCute
 code=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
 exec(compile(ast.fix_missing_locations(code),str(path),'exec'),result.__dict__)
 return result
contracts=manifest['launchers']
launcher_modules={}
for origin,contract in contracts.items():
 name=origin.rsplit('.',1)[0]
 current=sys.modules.get(name)
 target=actual_launcher(name,contract['path'])
 if current is not None:
  for attr in ('b12x_compile',):
   if hasattr(current,attr):setattr(target,attr,getattr(current,attr))
 launcher_modules[name]=target
packet_impl=launcher_modules['packed_fp8_transport_research.fused.packet_impl']
reg_impl=launcher_modules['moe_fp8_packet_regquant_20261114.packet_impl']
mapped=module('task3_dynamic_mapped',PATCHES/'b12x_research/fusion_research/task3_dynamic_mapped.py')
fp8_dynamic=module('task3_fp8_dynamic',PATCHES/'agrs_fp8_research/task3_fp8_dynamic.py')
for m in [phase1,dynamic,packet_dynamic,reg_dynamic,mapped,fp8_dynamic]:m.W4A8MaterializedPhase1Kernel=FC1Parent
for m in [phase2,dynamic,packet_dynamic,reg_dynamic,mapped,fp8_dynamic]:m.W4A8MaterializedPhase2Kernel=FC2Parent
module('materialized_fc1_regquant_20261115',PATCHES/'materialized_fc1_regquant_20261115/__init__.py')
m=module('materialized_fc1_regquant_20261115.phase1_register',fc1_manifest['source']);m.W4A8MaterializedPhase1Kernel=FC1Parent
m=module('task4_fc1_schedule.compact_a',PATCHES/'task4_fc1_schedule/compact_a.py');m.W4A8MaterializedPhase1Kernel=FC1Candidate
module('task4_fc2_metadata',PATCHES/'task4_fc2_metadata/__init__.py')
m=module('task4_fc2_metadata.candidate',PATCHES/'task4_fc2_metadata/candidate.py');m.W4A8MaterializedPhase2Kernel=FC2Candidate
compiler=module('b12x._lib.compiler',root_b12x/'_lib/compiler.py')
class Spec:
 def __init__(self,key):self.json_key=key
 @staticmethod
 def from_key(name,version,fields):return Spec(json.dumps([name,version,fields]))
compiler.KernelCompileSpec=Spec
records=[]
def original(func,*args,**kwargs):records.append(kwargs['compile_spec'].json_key);return'compiled'
original._task3_materialized_regquant=True
for m,attr in [(compiler,'compile'),*[(m,'b12x_compile')for m in launcher_modules.values()]]:setattr(m,attr,original)
fc1_gate=TASK4/'results/CPU-FIXTURE-NOT-GPU-FC1.json';fc2_gate=TASK4/'results/CPU-FIXTURE-NOT-GPU-FC2.json'
fg=dict(status='phase1_GPU_byte_exact_gate_passed',variant='compact_a',source=fc1_manifest,swiglu_limit=10.,cases=[dict(source_m=m,case=c,exact_intermediate_bytes=True,guards=True,tile_pattern='ragged')for m in [16,64,128]for c in ['full','partial','zero_rows','zero_input','mixed_scale','mixed_bscale','expert_tail','clamp_active','graph_live_change_1','graph_live_change_2']],timings=[dict(source_m=m,experts=64,tile_pattern='ragged')for m in [16,64,128]])
required=['full','constant','partial','zero_rows','zero_input','zero_route','mixed_scale','expert_tail','graph_changed_1','graph_changed_2']
gg=dict(status='passed',GPU_used=True,source=copy.deepcopy(base),cases=[],timings=[])
for m in [16,64,128]:
 for mode in ['store','atomic']:
  for g in [False,True]:
   for c in required+(['exact_collision']if mode=='atomic'else[]):gg['cases'].append(dict(source_m=m,mode=mode,per_expert_global=g,case=c,exact_output_bytes=True,output_guards=True,untouched_invalid_rows=True,inputs_unchanged=True,changed_inputs=c.startswith('graph_changed_')))
   gg['timings'].append(dict(source_m=m,mode=mode,per_expert_global=g,experts=64,tile_pattern='ragged',source_tiles=104,rows=104*m,reference_median_ms=1.,candidate_median_ms=1.))
read=Path.read_text;read_bytes=Path.read_bytes

def fake_read(path,*args,**kwargs):
 if path==fc1_gate:return json.dumps(fg)
 if path==fc2_gate:return json.dumps(gg)
 return read(path,*args,**kwargs)
def fake_bytes(path):
 if path in [fc1_gate,fc2_gate]:return fake_read(path).encode()
 return read_bytes(path)
worker=SimpleNamespace(model_runner=SimpleNamespace(model=None,cudagraph_manager=None))
with patch.object(Path,'read_text',fake_read),patch.object(Path,'read_bytes',fake_bytes),patch.dict(os.environ,{'TASK4_FC1_SCHEDULE_VARIANT':'compact_a','TASK4_FC1_SCHEDULE_GATE':str(fc1_gate),'TASK4_FC2_SERVING_NEXT':'1','TASK4_FC2_METADATA':'1','TASK4_FC2_METADATA_GATE':str(fc2_gate)}):
 fc1.install(worker)
 check('actual_FC1_installer_bound_regquant',reg_impl.b12x_compile is packet_impl.b12x_compile)
 sourcefile=inspect.getsourcefile
 with patch.object(inspect,'getsourcefile',lambda cls:base['source']if cls is FC2Parent else sourcefile(cls)):
  state=fc2.install(worker)
 check('actual_FC2_installer_bound_all_factories',all(m.W4A8MaterializedPhase2Kernel is phase2.W4A8MaterializedPhase2Kernel for m in [dynamic,packet_dynamic,reg_dynamic]))
 check('actual_final_compiler_identity',compiler.compile is packet_impl.b12x_compile is reg_impl.b12x_compile)
 factory=phase2.W4A8MaterializedPhase2Kernel
 check('supported_factory_candidate',isinstance(factory(source_tile_m=64),FC2Candidate))
 check('trellis_factory_parent',type(factory(source_tile_m=64,trellis_bits=3))is FC2Parent)
 check('direct_factory_parent',type(factory(source_tile_m=1,direct_routes=True))is FC2Parent)
 check('N64_factory_parent',type(factory(source_tile_m=64,n64_repacked=True))is FC2Parent)
 def _DynamicMoEW4A8Launch(k=4096,module_name='packed_fp8_transport_research.fused.packet_impl',source_m=64,external=True):
  backend=SimpleNamespace(materialized_phase1_kernel=FC1Candidate(),materialized_phase2_kernel=factory(source_tile_m=source_m,deterministic_output=True),external_materialized_fc1=external,external_materialized_fc2=external,w4a8_repacked=True)
  cls=launcher_modules[module_name]._DynamicMoEW4A8Launch
  return cls(backend,k,2048,4096,6)
 def launcher_args(launch):
  values=dict(down_alpha=SimpleNamespace(element_type=cutlass.Float32,shape=(64,)),global_scale=SimpleNamespace(element_type=cutlass.Float32,shape=(64,)),token_weights_ptr=SimpleNamespace(dtype=cutlass.Float32),scatter_ptr=SimpleNamespace(dtype=cutlass.BFloat16))
  parameters=list(inspect.signature(type(launch).__call__).parameters.values())[1:]
  return[values.get(p.name,SimpleNamespace())for p in parameters if p.default is inspect.Parameter.empty]
 args=launcher_args(_DynamicMoEW4A8Launch())
 launch=_DynamicMoEW4A8Launch();initial=Spec('ORIGINAL-KEY')
 result=compiler.compile(launch,*args,compile_spec=initial,dsl_compile_options='OptLevel2-CPU-fixture')
 check('combined_compile_executed',result=='compiled')
 key=records[-1]
 check('combined_cache_key_FC1_and_FC2',all(s in key for s in ['task4.fc1.schedule.frontend','task4.fc2.metadata.coverage.frontend','ORIGINAL-KEY',state['compile_closure_digest']]))
 check('FC1_stats_increment_under_FC2',fc1.status()['stats']['compile_calls']==1 and state['stats']['compile_calls']==1)
 launch2=_DynamicMoEW4A8Launch(1024);compiler.compile(launch2,*args,compile_spec=initial)
 check('unsupported_shape_declines_parent',type(launch2._kernel.materialized_phase2_kernel)is FC2Parent and state['stats']['compile_shape_fallback_calls']==1)
 launch3=_DynamicMoEW4A8Launch();args2=copy.copy(args);args2[list(inspect.signature(type(launch3).__call__).parameters).index('token_weights_ptr')-1]=SimpleNamespace(dtype=object());compiler.compile(launch3,*args2,compile_spec=initial)
 check('unsupported_dtype_declines_parent',type(launch3._kernel.materialized_phase2_kernel)is FC2Parent)
 missing=_DynamicMoEW4A8Launch()
 try:compiler.compile(missing,*args)
 except RuntimeError:check('missing_explicit_key_rejected',True)
 else:raise AssertionError('missing key accepted')
 # All five real source classes, both global layouts and sourceM16/64/128.
 from task4_fc2_serving import integration as old
 for name,mod in launcher_modules.items():
  for m in [16,64,128]:
   for global_layout in [(1,),(64,)]:
    current=_DynamicMoEW4A8Launch(module_name=name,source_m=m);arguments=launcher_args(current)
    index=list(inspect.signature(type(current).__call__).parameters).index('global_scale')-1
    arguments[index].shape=global_layout
    check('actual_signature_'+name+'_'+str(m)+'_'+str(global_layout),fc2.native_launch_support(current,arguments,{},contracts)==(True,'supported'))
    if name in ['task3_fusion_impl','task3_fp8_impl']:
     check('old_missing_alias_reproduced_'+name,old.native_launch_supported(current,arguments,{})is False)
    compiler.compile(current,*arguments,compile_spec=initial)
    check('all_alias_compiler_keeps_candidate',isinstance(current._kernel.materialized_phase2_kernel,FC2Candidate))
 current=_DynamicMoEW4A8Launch(module_name='task3_fusion_impl',external=False);arguments=launcher_args(current)
 check('inert_monolithic_candidate_declines',fc2.native_launch_support(current,arguments,{},contracts)==(False,'external_materialized_fc2_disabled'))
 compiler.compile(current,*arguments,compile_spec=initial)
 check('inert_monolithic_candidate_parent',type(current._kernel.materialized_phase2_kernel)is FC2Parent)
 current=_DynamicMoEW4A8Launch(module_name='task3_fp8_impl');arguments=launcher_args(current);origin=fc2.launcher_origin(current)
 altered=copy.deepcopy(contracts);altered[origin]['sha256']='0'*64
 check('stale_launcher_hash_declines',fc2.native_launch_support(current,arguments,{},altered)==(False,'launcher_source_hash'))
 altered=copy.deepcopy(contracts);altered[origin]['parameters'].pop()
 check('stale_launcher_signature_declines',fc2.native_launch_support(current,arguments,{},altered)==(False,'launcher_signature'))
 mod=sys.modules[type(current).__module__];saved=mod.__file__;mod.__file__='/unvetted/path.py'
 check('wrong_module_path_declines',fc2.native_launch_support(current,arguments,{},contracts)==(False,'launcher_module_identity'));mod.__file__=saved
 for field,attribute,value,reason in [('down_alpha','element_type',object(),'down_alpha_dtype'),('global_scale','element_type',object(),'global_scale_dtype'),('down_alpha','shape',(8,),'down_alpha_shape'),('global_scale','shape',(8,),'global_scale_shape'),('token_weights_ptr','dtype',object(),'route_dtype'),('scatter_ptr','dtype',object(),'output_dtype')]:
  current=_DynamicMoEW4A8Launch(module_name='task3_fp8_impl');arguments=launcher_args(current)
  index=list(inspect.signature(type(current).__call__).parameters).index(field)-1
  setattr(arguments[index],attribute,value)
  check('guard_'+reason,fc2.native_launch_support(current,arguments,{},contracts)==(False,reason))
 current=_DynamicMoEW4A8Launch(module_name='task3_fp8_impl');arguments=launcher_args(current);current._kernel.w4a8_repacked=False
 check('guard_repacked',fc2.native_launch_support(current,arguments,{},contracts)==(False,'not_repacked'))
 current=_DynamicMoEW4A8Launch(module_name='task3_fp8_impl');arguments=launcher_args(current)
 check('guard_argument_binding',fc2.native_launch_support(current,arguments[:2],{},contracts)==(False,'argument_binding'))
 raw=inspect.unwrap(type(current).__call__);original_code=raw.__code__
 raw.__code__=raw.__code__.replace(co_filename='/unvetted/forged.py')
 check('guard_code_origin',fc2.native_launch_support(current,arguments,{},contracts)==(False,'launcher_code_origin'))
 raw.__code__=original_code
 current=_DynamicMoEW4A8Launch(module_name='task3_fp8_impl');arguments=launcher_args(current)
 raw=inspect.unwrap(type(current).__call__);original_code=raw.__code__;raw._original_code=original_code
 raw.__code__=raw.__code__.replace(co_filename='<cutlass-rewritten>')
 check('preprocessed_original_code_attestation',fc2.native_launch_support(current,arguments,{},contracts)==(True,'supported'))
 raw.__code__=original_code;del raw._original_code
 check('fallback_reasons_recorded',any('external_materialized_fc2_disabled'in k for k in state['stats']['fallback_by_origin_source_m_reason']))
 check('origin_sourceM_and_context_recorded',len(state['stats']['compiled_by_origin_source_m'])==15 and bool(state['stats']['compile_contexts']))
 # Invalid matrix fixture cases must fail, not turn into synthetic acceptance.
 for name,mutate in [('incomplete',lambda x:x['cases'].pop()),('not_completed',lambda x:x.update(status='running')),('wrong_experts',lambda x:x['timings'][0].update(experts=8)),('bad_guards',lambda x:x['cases'][0].update(output_guards=False)),('stale_source',lambda x:x['source'].update(source_sha256='0'*64))]:
  saved=copy.deepcopy(gg);mutate(gg)
  try:fc2.verify_gate(fc2_gate,base)
  except RuntimeError:check('gate_rejects_'+name,True)
  else:raise AssertionError(name)
  gg=saved
 # Boundaries use fresh workers only, before importing device code.
 for bad in [SimpleNamespace(model_runner=SimpleNamespace(model=object(),cudagraph_manager=None)),SimpleNamespace(model_runner=SimpleNamespace(model=None,cudagraph_manager=object()))]:
  fc2._STATE=None
  try:fc2.install(bad)
  except RuntimeError:check('reject_loaded_worker',True)
  else:raise AssertionError('loaded worker accepted')
# New extension syntax and explicit ordering are also checked as source;
# full model lifecycle still requires a future controlled fresh worker gate.
extension_ast=ast.parse((ROOT/'extension.py').read_text())
check('next_extension_syntax',bool(extension_ast.body))
# Execute the real independent worker extension with inert existing hooks.
from contextlib import redirect_stderr
import io
events=[]
class FakeCapBase:
 def init_worker_extension(self):events.append('parent')
 def task3_execution_pipeline_status(self):return {'parent_preserved':True}
parent=module('task4_indexer_cap_worker.extension',PATCHES/'task4_indexer_cap_worker/extension.py');parent.IndexerCallCapWorkerExtension=FakeCapBase
attention=module('task4_attention_second.serving',PATCHES/'task4_attention_second/serving.py')
attention.install=lambda:events.append('attention')or{'active':True};attention.status=lambda:{'active':True}
indexer=module('task4_indexer_ragged.integration',PATCHES/'task4_indexer_ragged/integration.py')
indexer.install=lambda:events.append('indexer')or{'active':True};indexer.get_stats=lambda:[{'fast_calls':1}]
packet=module('task4_packet_vector.integration',PATCHES/'task4_packet_vector/integration.py')
packet.install=lambda worker:events.append('packet')or{'active':True};packet.status=lambda:{'active':True}
from task4_fc2_serving_next.extension import FC2CoverageWorkerExtension
ext=FC2CoverageWorkerExtension();ext.vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=2))
with patch.dict(os.environ,{'TASK4_FC2_SERVING_NEXT':'1','TASK4_FC2_METADATA':'1','TASK4_ATTENTION_NATIVE_LOAD':'1','TASK4_ATTENTION_PARALLEL_FOOTER':'0','TASK4_INDEXER_RAGGED':'1','TASK4_PACKET_VECTOR':'1'}),patch.object(fc1,'install',lambda worker:events.append('FC1')or{'active':True}),patch.object(fc2,'install',lambda worker:events.append('FC2')or state),patch.object(fc2,'status',lambda:state),redirect_stderr(io.StringIO()):
 ext.init_worker_extension()
 check('actual_extension_exact_hook_order',events==['attention','parent','indexer','FC1','FC2','packet'])
 status=ext.task3_execution_pipeline_status()
 check('actual_extension_parent_and_FC2_status',status['parent_preserved']and status['fc2_metadata_overlay']['data_parallel_rank']==2)
result=dict(status='CPU_actual_source_standin_composition_passed',GPU_used=False,CUDA_imported=any(x.startswith('cuda')or x=='torch'for x in sys.modules),synthetic_gate_fixtures='in-memory ONLY; not files and not actual GPU evidence',checks=checks,FC1_stats=fc1.status()['stats'],FC2_stats=state['stats'])
assert not result['CUDA_imported']
(ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

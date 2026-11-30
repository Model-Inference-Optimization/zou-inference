"""Execute actual FC1+FC2 installers with CPU stand-ins; fixtures are NOT GPU evidence."""
from pathlib import Path
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
import copy,hashlib,importlib,inspect,json,os,sys
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2];PATCHES=ROOT.parent
sys.path.insert(0,str(PATCHES))
# Load installers before stubbing dependency packages. Both imports are stdlib-only.
from task4_fc2_serving import integration as fc2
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
for m in [phase1,dynamic,packet_dynamic,reg_dynamic]:m.W4A8MaterializedPhase1Kernel=FC1Parent
for m in [phase2,dynamic,packet_dynamic,reg_dynamic]:m.W4A8MaterializedPhase2Kernel=FC2Parent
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
for m,attr in [(compiler,'compile'),(packet_impl,'b12x_compile'),(reg_impl,'b12x_compile')]:setattr(m,attr,original)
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
with patch.object(Path,'read_text',fake_read),patch.object(Path,'read_bytes',fake_bytes),patch.dict(os.environ,{'TASK4_FC1_SCHEDULE_VARIANT':'compact_a','TASK4_FC1_SCHEDULE_GATE':str(fc1_gate),'TASK4_FC2_METADATA':'1','TASK4_FC2_METADATA_GATE':str(fc2_gate)}):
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
 class _DynamicMoEW4A8Launch:
  __module__='packed_fp8_transport_research.fused.packet_impl'
  def __init__(self,k=4096):self._k=k;self._n=2048;self._kernel=SimpleNamespace(materialized_phase1_kernel=FC1Candidate(),materialized_phase2_kernel=factory(source_tile_m=64,deterministic_output=True),external_materialized_fc2=True,w4a8_repacked=True)
  def __call__(self,down_alpha,global_scale,token_weights_ptr,scatter_ptr):pass
 args=[SimpleNamespace(element_type=cutlass.Float32,shape=(64,)),SimpleNamespace(element_type=cutlass.Float32,shape=(64,)),SimpleNamespace(dtype=cutlass.Float32),SimpleNamespace(dtype=cutlass.BFloat16)]
 launch=_DynamicMoEW4A8Launch();initial=Spec('ORIGINAL-KEY')
 result=compiler.compile(launch,*args,compile_spec=initial,dsl_compile_options='OptLevel2-CPU-fixture')
 check('combined_compile_executed',result=='compiled')
 key=records[-1]
 check('combined_cache_key_FC1_and_FC2',all(s in key for s in ['task4.fc1.schedule.frontend','task4.fc2.metadata.frontend','ORIGINAL-KEY',state['compile_closure_digest']]))
 check('FC1_stats_increment_under_FC2',fc1.status()['stats']['compile_calls']==1 and state['stats']['compile_calls']==1)
 launch2=_DynamicMoEW4A8Launch(1024);compiler.compile(launch2,*args,compile_spec=initial)
 check('unsupported_shape_declines_parent',type(launch2._kernel.materialized_phase2_kernel)is FC2Parent and state['stats']['compile_shape_fallback_calls']==1)
 args2=copy.copy(args);args2[2]=SimpleNamespace(dtype=object());launch3=_DynamicMoEW4A8Launch();compiler.compile(launch3,*args2,compile_spec=initial)
 check('unsupported_dtype_declines_parent',type(launch3._kernel.materialized_phase2_kernel)is FC2Parent)
 missing=_DynamicMoEW4A8Launch()
 try:compiler.compile(missing,*args)
 except RuntimeError:check('missing_explicit_key_rejected',True)
 else:raise AssertionError('missing key accepted')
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
# Execute the real optional extension against an inert FC1 base; verifies
# super-before-FC2 order and inherited parent status rather than only MRO text.
events=[]
class FakeFC1Extension:
 def init_worker_extension(self):events.append('FC1')
 def task3_execution_pipeline_status(self):return {'FC1_parent_preserved':True}
ext_parent=module('task4_fc1_schedule.extension',PATCHES/'task4_fc1_schedule/extension.py');ext_parent.FC1ScheduleWorkerExtension=FakeFC1Extension
from task4_fc2_serving.extension import FC2MetadataWorkerExtension
ext=FC2MetadataWorkerExtension();ext.vllm_config=SimpleNamespace(parallel_config=SimpleNamespace(data_parallel_rank=2))
def fake_install(worker):events.append('FC2');return state
with patch.object(fc2,'install',fake_install),patch.object(fc2,'status',lambda:state):
 ext.init_worker_extension()
 check('extension_parent_then_FC2',events==['FC1','FC2'])
 result_status=ext.task3_execution_pipeline_status()
 check('extension_preserves_parent_status',result_status['FC1_parent_preserved']and result_status['fc2_metadata_overlay']['data_parallel_rank']==2)
result=dict(status='CPU_fake_composition_passed',GPU_used=False,CUDA_imported=any(x.startswith('cuda')or x=='torch'for x in sys.modules),synthetic_gate_fixtures='in-memory ONLY; not files and not actual GPU evidence',checks=checks,FC1_stats=fc1.status()['stats'],FC2_stats=state['stats'])
assert not result['CUDA_imported']
(ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

"""Inactive fresh-worker FC2 factory/compiler overlay; stdlib-only import."""
from pathlib import Path
import functools,hashlib,inspect,json,os,sys
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2];_STATE=None

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def verify_sources():
 manifest=json.loads((ROOT/'manifest.json').read_text())
 for name,want in manifest['sources'].items():
  if sha(name)!=want:raise RuntimeError('FC2 serving source drift: '+name)
 base=json.loads(Path(manifest['candidate_manifest']).read_text())
 for name,want in base['sources'].items():
  if sha(name)!=want:raise RuntimeError('FC2 candidate closure drift: '+name)
 return manifest,base

def verify_gate(path,base):
 path=Path(path).resolve()
 if not path.is_relative_to(TASK4/'results'):raise RuntimeError('FC2 gate outside task4/results')
 gate=json.loads(path.read_text())
 if gate.get('status')!='passed'or gate.get('GPU_used')is not True:raise RuntimeError('Complete FC2 GPU gate required')
 if gate.get('source')!=base:raise RuntimeError('FC2 gate source closure mismatch')
 required={'full','constant','partial','zero_rows','zero_input','zero_route','mixed_scale','expert_tail','graph_changed_1','graph_changed_2'}
 cases=gate.get('cases',[])
 for m in [16,64,128]:
  for mode in ['store','atomic']:
   for global_layout in [False,True]:
    subset=[r for r in cases if r.get('source_m')==m and r.get('mode')==mode and r.get('per_expert_global')is global_layout]
    names=required|({'exact_collision'}if mode=='atomic'else set())
    if len(subset)!=len(names)or{r.get('case')for r in subset}!=names:raise RuntimeError('Incomplete FC2 GPU case matrix')
    if not all(all(r.get(k)is True for k in ['exact_output_bytes','output_guards','untouched_invalid_rows','inputs_unchanged'])for r in subset):raise RuntimeError('Missing FC2 numeric/guard coverage')
    if not all(r.get('changed_inputs')is True for r in subset if r['case'].startswith('graph_changed_')):raise RuntimeError('Missing changed-input graph coverage')
 timings=gate.get('timings',[])
 keys={(m,mode,g)for m in [16,64,128]for mode in ['store','atomic']for g in [False,True]}
 if len(timings)!=len(keys)or{(r.get('source_m'),r.get('mode'),r.get('per_expert_global'))for r in timings}!=keys:raise RuntimeError('Complete FC2 timing/shape matrix required')
 if not all(r.get('experts')==64 and r.get('tile_pattern')=='ragged'and r.get('source_tiles')==104 and r.get('rows')==104*r.get('source_m',0)and r.get('reference_median_ms',0)>0 and r.get('candidate_median_ms',0)>0 for r in timings):raise RuntimeError('Complete64-expert ragged FC2 gate required')
 return gate

def make_factory(Parent,Candidate,stats):
 signature=inspect.signature(Parent.__init__)
 def factory(*args,**kwargs):
  bound=signature.bind(None,*args,**kwargs);bound.apply_defaults();params=dict(bound.arguments);params.pop('self',None)
  supported=params['source_tile_m']in [16,64,128]and params['trellis_bits']is None and not any(params[k]for k in ['trellis_direct_lut','n64_repacked','n64_tail','direct_routes'])
  if not supported:
   stats['factory_fallback_calls']+=1;return Parent(*args,**kwargs)
  stats['factory_candidate_calls']+=1
  result=Candidate(*args,**kwargs);result._task4_fc2_constructor=dict(params)
  return result
 factory.__name__='W4A8MaterializedPhase2Kernel';factory._task4_fc2_factory=True;factory._task4_parent=Parent
 return factory

def native_launch_supported(func,args,kwargs):
 backend=getattr(func,'_kernel',None)
 if type(func).__name__!='_DynamicMoEW4A8Launch'or type(func).__module__ not in ['b12x.moe.fused_moe._impl','packed_fp8_transport_research.fused.packet_impl','moe_fp8_packet_regquant_20261114.packet_impl']:return False
 if getattr(func,'_k',None)!=4096 or getattr(func,'_n',None)!=2048 or not getattr(backend,'external_materialized_fc2',False)or not getattr(backend,'w4a8_repacked',False):return False
 import cutlass
 try:
  signature=inspect.signature(type(func).__call__)
  params={k:v for k,v in kwargs.items()if k in signature.parameters}
  bound=signature.bind(func,*args,**params).arguments
  for key in ['down_alpha','global_scale']:
   value=bound[key]
   if value.element_type is not cutlass.Float32:return False
  if tuple(bound['down_alpha'].shape)!=(64,)or tuple(bound['global_scale'].shape)not in [(1,),(64,)]:return False
  if bound['token_weights_ptr'].dtype is not cutlass.Float32 or bound['scatter_ptr'].dtype is not cutlass.BFloat16:return False
 except (TypeError,ValueError,KeyError,AttributeError):return False
 return True

def make_compile_wrapper(previous,Parent,Candidate,closure_digest,stats):
 @functools.wraps(previous)
 def overlay(func,*args,**kwargs):
  backend=getattr(func,'_kernel',None);phase2=getattr(backend,'materialized_phase2_kernel',None)
  if isinstance(phase2,Candidate):
   # Actual _DynamicMoELaunch exposes these compile-time model dimensions.
   # Decline all other launch ABIs; factory construction alone is not evidence.
   if not native_launch_supported(func,args,kwargs):
    params=getattr(phase2,'_task4_fc2_constructor',None)
    if params is None:raise RuntimeError('FC2 candidate constructor provenance missing')
    backend.materialized_phase2_kernel=Parent(**params);stats['compile_shape_fallback_calls']+=1
   else:
    spec=kwargs.get('compile_spec')
    if spec is None:raise RuntimeError('FC2 explicit compile_spec required')
    from b12x._lib.compiler import KernelCompileSpec
    # The previous FC1 wrapper receives this key and adds its own digest.
    kwargs['compile_spec']=KernelCompileSpec.from_key('task4.fc2.metadata.frontend',1,(spec.json_key,closure_digest,4096,2048,64,'Float32-route-down-global','BF16-output'))
    stats['compile_calls']+=1
    key=str((phase2.source_tile_m,phase2.tile_m,phase2.stages,phase2.deterministic_output))
    stats['compute_shapes'][key]=stats['compute_shapes'].get(key,0)+1
  return previous(func,*args,**kwargs)
 for marker in ['_task3_materialized_regquant','_task4_fc1_schedule']:
  if getattr(previous,marker,False):setattr(overlay,marker,True)
 overlay._task4_fc2_metadata=True;overlay._task4_previous=previous
 return overlay

def replace_bindings(modules,Parent,factory,previous,overlay,package):
 changed=[];compile_changed=[]
 for name,module in list(modules.items()):
  file=getattr(module,'__file__',None)
  if not file:continue
  path=Path(file).resolve()
  if not(path.is_relative_to(TASK4)or path.is_relative_to(package)):continue
  if getattr(module,'W4A8MaterializedPhase2Kernel',None)is Parent:
   module.W4A8MaterializedPhase2Kernel=factory;changed.append(name)
  for attr in ['compile','b12x_compile']:
   if getattr(module,attr,None)is previous:setattr(module,attr,overlay);compile_changed.append(name+'.'+attr)
 return changed,compile_changed

def install(worker):
 global _STATE
 if _STATE is not None:raise RuntimeError('FC2 serving already installed')
 if os.environ.get('TASK4_FC2_METADATA')!='1':raise RuntimeError('Explicit FC2 opt-in required')
 runner=getattr(worker,'model_runner',None)
 if runner is None or getattr(runner,'model',None)is not None or getattr(runner,'cudagraph_manager',None)is not None:raise RuntimeError('FC2 requires fresh worker before model/graph loading')
 manifest,base=verify_sources();gate_path=Path(os.environ['TASK4_FC2_METADATA_GATE']).resolve();verify_gate(gate_path,base)
 from b12x.moe._shared.kernels import w4a8_phase2,dynamic
 from packed_fp8_transport_research.fused import packet_dynamic,packet_impl
 # The regquant packet route is separately compiled and binds its own class.
 from moe_fp8_packet_regquant_20261114 import packet_dynamic as regquant_dynamic,packet_impl as regquant_impl
 from task4_fc2_metadata.candidate import W4A8MaterializedPhase2Kernel as Candidate
 from task4_fc1_schedule import integration as fc1
 Parent=w4a8_phase2.W4A8MaterializedPhase2Kernel
 if sha(inspect.getsourcefile(Parent))!=base['source_sha256']:raise RuntimeError('Unexpected FC2 parent factory')
 modules=[w4a8_phase2,dynamic,packet_dynamic,regquant_dynamic]
 if not all(m.W4A8MaterializedPhase2Kernel is Parent for m in modules):raise RuntimeError('FC2 parent identity mismatch')
 previous=packet_impl.b12x_compile
 if not getattr(previous,'_task4_fc1_schedule',False)or not getattr(previous,'_task3_materialized_regquant',False):raise RuntimeError('Install FC2 after reviewed FC1 schedule/compiler chain')
 fc1_state=fc1.status()
 if not fc1_state or not fc1_state.get('active'):raise RuntimeError('FC1 schedule state inactive')
 if regquant_impl.b12x_compile is not previous:raise RuntimeError('Packet regquant compiler identity mismatch')
 from b12x._lib import compiler
 if compiler.compile is not previous:raise RuntimeError('Final b12x compiler identity mismatch')
 stats=dict(factory_candidate_calls=0,factory_fallback_calls=0,compile_shape_fallback_calls=0,compile_calls=0,compute_shapes={})
 digest=hashlib.sha256(json.dumps({'fc2':base['sources'],'serving':manifest['sources']},sort_keys=True).encode()).hexdigest()
 factory=make_factory(Parent,Candidate,stats);overlay=make_compile_wrapper(previous,Parent,Candidate,digest,stats)
 import b12x
 changed,compile_changed=replace_bindings(sys.modules,Parent,factory,previous,overlay,Path(b12x.__file__).resolve().parent)
 if not all(m.W4A8MaterializedPhase2Kernel is factory for m in modules)or any(m.b12x_compile is not overlay for m in [packet_impl,regquant_impl])or compiler.compile is not overlay:raise RuntimeError('FC2 bindings not fully installed')
 _STATE=dict(active=True,generation=os.environ.get('TASK4_LAUNCH_GENERATION'),gate=str(gate_path),gate_sha256=sha(gate_path),manifest_sha256=sha(ROOT/'manifest.json'),candidate_manifest_sha256=sha(manifest['candidate_manifest']),compile_closure_digest=digest,factory_modules=changed,compiler_modules=compile_changed,stats=stats,parent_fc1_stats=fc1_state['stats'],model_correctness='pending',end_to_end_gain=None,captured_graph_hot_switch=False)
 return _STATE

def status():return _STATE or {'active':False}

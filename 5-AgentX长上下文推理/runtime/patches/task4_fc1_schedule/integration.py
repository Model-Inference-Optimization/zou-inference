"""Inactive-by-default FC1 factory overlay, enabled only with exact GPU evidence."""
from pathlib import Path
import hashlib,importlib,json,os,sys
R=Path(__file__).resolve().parent
TASK4=R.parents[2]
_STATE=None

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('FC1 schedule overlay already installed')
    variant=os.environ.get('TASK4_FC1_SCHEDULE_VARIANT')
    manifest=json.loads((R/'manifest.json').read_text())
    if not isinstance(variant,str) or variant+'.py' not in manifest['variants']:raise RuntimeError('Explicit reviewed variant required')
    for name,want in manifest['variants'].items():
        if sha(R/name)!=want:raise RuntimeError('FC1 candidate source drift')
    if sha(manifest['source'])!=manifest['source_sha256']:raise RuntimeError('FC1 parent source drift')
    if sha(manifest['helper_source'])!=manifest['helper_sha256']:raise RuntimeError('FC1 helper source drift')
    for name,want in manifest['gate_sources'].items():
        if sha(R/name)!=want:raise RuntimeError('FC1 gate source drift')
    gate_path=Path(os.environ['TASK4_FC1_SCHEDULE_GATE']).resolve()
    if not gate_path.is_relative_to(TASK4/'results'):raise RuntimeError('GPU evidence outside task4')
    gate=json.loads(gate_path.read_text())
    if gate.get('status')!='phase1_GPU_byte_exact_gate_passed' or gate.get('variant')!=variant:raise RuntimeError('Missing matching GPU byte gate')
    if gate.get('source',{}).get('variants',{}).get(variant+'.py')!=manifest['variants'][variant+'.py']:raise RuntimeError('Stale GPU source')
    tested=gate.get('source',{})
    for key in ('source','source_sha256','helper_source','helper_sha256','gate_sources'):
        if tested.get(key)!=manifest.get(key):raise RuntimeError('Stale GPU source closure: '+key)
    if gate.get('swiglu_limit')!=10.0:raise RuntimeError('Production SwiGLU clamp gate missing')
    cases=gate.get('cases',[])
    required={'full','partial','zero_rows','zero_input','mixed_scale','mixed_bscale','expert_tail','clamp_active','graph_live_change_1','graph_live_change_2'}
    for m in (16,64,128):
        subset=[x for x in cases if x.get('source_m')==m]
        if {x.get('case') for x in subset}!=required or not all(x.get('exact_intermediate_bytes') and x.get('guards') and x.get('tile_pattern')=='ragged' for x in subset):raise RuntimeError('Incomplete ragged GPU gate')
    timings=gate.get('timings',[])
    if len(timings)!=3 or {x.get('source_m') for x in timings}!={16,64,128} or not all(x.get('experts')==64 and x.get('tile_pattern')=='ragged' for x in timings):raise RuntimeError('Complete 64-expert ragged GPU test required')
    runner=getattr(worker,'model_runner',None)
    if runner is None or getattr(runner,'model',None) is not None or getattr(runner,'cudagraph_manager',None) is not None:raise RuntimeError('Fresh worker before model/graph loading required')
    from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as Parent
    Candidate=importlib.import_module('task4_fc1_schedule.'+variant).W4A8MaterializedPhase1Kernel
    from b12x._lib import compiler
    from b12x.moe._shared.kernels import w4a8_phase1,dynamic
    from packed_fp8_transport_research.fused import packet_dynamic,packet_impl
    modules=(w4a8_phase1,dynamic,packet_dynamic)
    if not all(m.W4A8MaterializedPhase1Kernel is Parent for m in modules):raise RuntimeError('Parent factory composition mismatch')
    previous=packet_impl.b12x_compile
    if not getattr(previous,'_task3_materialized_regquant',False):raise RuntimeError('Missing parent compiler wrapper')
    digest=manifest['variants'][variant+'.py']
    stats={'compile_calls':0,'compute_shapes':{}}
    def compile_overlay(func,*args,**kwargs):
        phase1=getattr(getattr(func,'_kernel',None),'materialized_phase1_kernel',None)
        if isinstance(phase1,Candidate):
            spec=kwargs.get('compile_spec')
            if spec is None:raise RuntimeError('Pinned explicit compile spec required')
            from b12x._lib.compiler import KernelCompileSpec
            kwargs['compile_spec']=KernelCompileSpec.from_key('task4.fc1.schedule.frontend',2,(spec.json_key,digest,manifest['source_sha256'],manifest['helper_sha256']))
            stats['compile_calls']+=1
            key=str((phase1.source_tile_m,phase1.tile_m,phase1.stages))
            stats['compute_shapes'][key]=stats['compute_shapes'].get(key,0)+1
        return previous(func,*args,**kwargs)
    compile_overlay._task3_materialized_regquant=True
    compile_overlay._task4_fc1_schedule=True
    import b12x
    package=Path(b12x.__file__).resolve().parent
    changed=[];compile_changed=[]
    for name,module in list(sys.modules.items()):
        file=getattr(module,'__file__',None)
        if not file:continue
        path=Path(file).resolve()
        if not (path.is_relative_to(TASK4) or path.is_relative_to(package)):continue
        if getattr(module,'W4A8MaterializedPhase1Kernel',None) is Parent:
            setattr(module,'W4A8MaterializedPhase1Kernel',Candidate);changed.append(name)
        for attr in ('compile','b12x_compile'):
            if getattr(module,attr,None) is previous:
                setattr(module,attr,compile_overlay);compile_changed.append(name+'.'+attr)
    if not all(m.W4A8MaterializedPhase1Kernel is Candidate for m in modules) or packet_impl.b12x_compile is not compile_overlay:raise RuntimeError('FC1 factory not fully composed')
    _STATE={'active':True,'variant':variant,'source_sha256':digest,'parent_sha256':manifest['source_sha256'],'helper_sha256':manifest['helper_sha256'],'integration_sha256':sha(__file__),'extension_sha256':sha(R/'extension.py'),'gate':str(gate_path),'gate_sha256':sha(gate_path),'factory_modules':changed,'compiler_modules':compile_changed,'stats':stats,'generation':os.environ.get('TASK4_LAUNCH_GENERATION'),'model_correctness':'pending','end_to_end_gain':None}
    return _STATE

def status():return _STATE

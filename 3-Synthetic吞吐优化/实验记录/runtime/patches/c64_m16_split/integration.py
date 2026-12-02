"""Fresh-worker install, normal routing/weights/scratch remain native."""
from __future__ import annotations
from pathlib import Path
import hashlib,json,os,sys,types
HERE=Path(__file__).resolve().parent
_ORIGINAL_EXECUTE=None
_STATE=None

def verify_sources():
    upstream=json.loads((HERE/'source-pins.json').read_text())
    for path,digest in upstream.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('M16 split upstream drift: '+path)
    files=json.loads((HERE/'generated-manifest.json').read_text())
    for name,digest in files.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('M16 split candidate drift: '+name)
    return upstream,files

def original_execute():
    if _ORIGINAL_EXECUTE is None:raise RuntimeError('M16 split not installed')
    return _ORIGINAL_EXECUTE

def replace_execute_cell(fn,old,new):
    # PacketExperts.apply/warmup -> captured run_fields -> captured execute.
    # Touch exactly the reviewed execute cell, no module-global package patch.
    functions=[];seen=set()
    def visit(f):
        if not isinstance(f,types.FunctionType) or id(f) in seen:return
        seen.add(id(f));functions.append(f)
        for cell in f.__closure__ or ():
            try:value=cell.cell_contents
            except ValueError:continue
            if isinstance(value,types.FunctionType):visit(value)
    visit(fn);changed=[]
    for f in functions:
        for name,cell in zip(f.__code__.co_freevars,f.__closure__ or ()):
            if name=='execute' and cell.cell_contents is old:
                cell.cell_contents=new;changed.append(f.__qualname__)
    return changed

def install(worker=None):
    global _ORIGINAL_EXECUTE,_STATE
    if _STATE is not None:raise RuntimeError('fresh M16 split worker required')
    if os.environ.get('SYN_C64_M16_SPLIT')!='1':raise RuntimeError('M16 split requires explicit opt-in')
    upstream,files=verify_sources()
    if worker is not None:
        runner=getattr(worker,'model_runner',None)
        if runner is None or getattr(runner,'model',None) is not None or getattr(runner,'cudagraph_manager',None) is not None:
            raise RuntimeError('install after parent extension and before model/graphs')
        from balanced_k4_20261115.overlay import eligible
        if not eligible(worker.vllm_config):raise RuntimeError('selected TP1 DP4 EP4 K4 only')
    from packed_fp8_transport_research.fused import packet_impl as base
    from packed_fp8_transport_research.fused import worker_bootstrap as bootstrap
    from b12x_ep_adapter_v2 import _vllm_b12x
    from . import packet_impl as candidate
    if bootstrap._STATE is None:raise RuntimeError('install selected packet parent first')
    old=base.run_prequant
    if getattr(old,'__module__',None)!='packed_fp8_transport_research.fused.packet_impl':
        raise RuntimeError('unexpected packet execute binding')
    cls=_vllm_b12x.B12xExperts
    changed=[]
    # Warmup/apply share the same execute cell; one replacement updates both.
    for parent in cls.__mro__:
        for name in ('apply','warmup_launches'):
            fn=vars(parent).get(name)
            if fn is not None:changed+=replace_execute_cell(fn,old,candidate.run_prequant)
    if not changed:raise RuntimeError('reviewed packet execute closure not found')
    _ORIGINAL_EXECUTE=old
    base.run_prequant=candidate.run_prequant
    _STATE={'installed':True,'rows':[256,320],'geometry':[64,4096,2048,6],
        'plain_M16_external_FC1_FC2':True,'shared_input':'real native token-major producer',
        'workspace':'unchanged native full W4A8 intermediate allocation; runtime size asserted',
        'prepare_weight_representation':'unchanged native QMMA_REPACKED/N256 weights',
        'closure_cells':changed,'source_key':candidate._C64_SOURCE_KEY,'source_pins':upstream,
        'generated_hashes':files,'GPU_qualified':False,'full_model_quality_established':False}
    return status()

def status():
    candidate=sys.modules.get('c64_m16_split.packet_impl')
    return {'installation':_STATE,'counters':dict(candidate._C64_COUNTS) if candidate else {},
            'counter_scope':'Python dispatch/compilation calls, not CUDA graph replays'}

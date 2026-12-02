"""One fresh pre-model FC1 register overlay; deterministic route contract kept."""
from hashlib import sha256
import functools
import inspect
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
_STATE=None
NATIVE_SHA='224038306aca2f88944bc20910a85aeb812cce395439d5bfb85dda5100cb713c'


def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('Fresh FC1det only')
    if os.environ.get('TASK4_EP_DIAG_REGQUANT')!='1':raise RuntimeError('ExplicitFC1det optin')
    runner=worker.model_runner
    if getattr(runner,'model',None)is not None or getattr(runner,'cudagraph_manager',None)is not None:raise RuntimeError('Beforemodel/graph only')
    from epdiag import integration as parent
    if not parent.status().get('active'):raise RuntimeError('NativeEPdet parent required')
    parent.verify()
    gate_path=Path(os.environ.get('TASK4_EP_DIAG_FC1_GATE','')).resolve()
    if not gate_path.is_relative_to(Path('/home/zoujiarui/aiinfra/task4/results'))or not gate_path.is_file():raise RuntimeError('Explicit own standaloneFC1det GPUgate required')
    gate=json.loads(gate_path.read_text());candidate_sha=sha256((HERE/'phase1_register.py').read_bytes()).hexdigest()
    required={'full','partial','zero_rows','zero_input','mixed_scale','graph_live_change_1','graph_live_change_2'}
    cases=[r for r in gate.get('cases',[])if r.get('source_m')==128]
    timings=[r for r in gate.get('timings',[])if r.get('source_m')==128]
    if gate.get('status')!='phase1_GPU_byte_exact_gate_passed'or gate.get('source',{}).get('generated_sha256',{}).get('phase1_register.py')!=candidate_sha or len(cases)!=7 or {r.get('case')for r in cases}!=required or not all(r.get('exact_intermediate_bytes')and r.get('guards')for r in cases)or len(timings)!=1 or timings[0].get('experts')!=64:raise RuntimeError('Completeexact FC1det source128/E64 gate required')
    from b12x.moe._shared.kernels import dynamic,w4a8_phase1
    from b12x.moe.fused_moe import _impl
    from b12x._lib import compiler
    from .phase1_register import W4A8MaterializedPhase1Kernel as Candidate
    Original=w4a8_phase1.W4A8MaterializedPhase1Kernel
    if sha256(Path(inspect.getsourcefile(Original)).read_bytes()).hexdigest()!=NATIVE_SHA or dynamic.W4A8MaterializedPhase1Kernel is not Original:raise RuntimeError('ExactnativeFC1 factory identity required')
    previous=compiler.compile
    if _impl.b12x_compile is not previous or getattr(previous,'_epdiag_fc1det',False):raise RuntimeError('Exactnativecompiler chain required')
    digest=sha256(b''.join((HERE/name).read_bytes()for name in('phase1_register.py','register_quant.py'))).hexdigest()
    @functools.wraps(previous)
    def compiled(func,*args,**kwargs):
        kernel=getattr(func,'_kernel',None);phase1=getattr(kernel,'materialized_phase1_kernel',None)
        if isinstance(phase1,Candidate):
            if not phase1.deterministic_output or not phase1.task3_register_epilogue:raise RuntimeError('FC1det candidate actualconstructor contract')
            spec=kwargs.get('compile_spec')
            if spec is None:raise RuntimeError('Explicitnativecompile spec required')
            from b12x._lib.compiler import KernelCompileSpec
            kwargs['compile_spec']=KernelCompileSpec.from_key('epdiag.fc1.register.deterministic',1,(spec.json_key,digest,'pairidx//topk','BF16thenMXFP8'))
        return previous(func,*args,**kwargs)
    compiled._epdiag_fc1det=True
    # Three exact bindings; no broad module traversal, packet ABI or transport.
    w4a8_phase1.W4A8MaterializedPhase1Kernel=Candidate;dynamic.W4A8MaterializedPhase1Kernel=Candidate
    compiler.compile=compiled;_impl.b12x_compile=compiled
    _STATE=dict(gate=str(gate_path),gate_sha256=sha256(gate_path.read_bytes()).hexdigest(),active=True,generation=os.environ['TASK4_LAUNCH_GENERATION'],candidate_sha256=sha256((HERE/'phase1_register.py').read_bytes()).hexdigest(),compile_source_digest=digest,math='sameBF16activationrounding+MXFP8requant;deterministicpairmap',GPU_qualified=False,formal_eligible=False)
    print('[epdiag-fc1-regquant] '+json.dumps(_STATE),flush=True)
    return _STATE


def status():return _STATE or dict(active=False)

"""Explicit fresh-process 8K service allocation guard, original model math."""
from pathlib import Path
import ast, functools, hashlib, json, os, sys
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PROFILE='syn-c64-k4-service-context8192-v1'
_STATE=None

def verify_sources():
    manifest=json.loads((HERE/'source-manifest.json').read_text())
    for relative,expected in manifest['experiment_files'].items():
        if hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Short-context source drift: '+relative)
    native=Path(manifest['native_root'])
    for relative,expected in manifest['native_files'].items():
        if hashlib.sha256((native/relative).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Short-context native drift: '+relative)
    return manifest

def install_profile_bindings():
    global _STATE
    if os.environ.get('SYN_SHORT_CONTEXT')!='8192':
        raise RuntimeError('Explicit SYN_SHORT_CONTEXT=8192 required')
    if _STATE is not None:
        assert_bindings()
        return _STATE
    manifest=verify_sources()
    from balanced_k4_20261115 import overlay,mixed_overlay,ragged_overlay
    if (overlay._STATE is not None or overlay._MANAGERS
            or mixed_overlay._STATE is not None or ragged_overlay._STATE is not None):
        raise RuntimeError('Short-context qualification must precede worker installation')
    original=overlay.eligible
    if original.__closure__ or hasattr(original,'_short_context_profile'):
        raise RuntimeError('Unexpected eligible binding')
    path=Path(overlay.__file__).resolve()
    if path!=HERE.parent/'balanced_k4_20261115/overlay.py':
        raise RuntimeError('Unexpected eligibility source module')
    raw=path.read_text()
    tree=ast.parse(raw)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='eligible']
    if len(nodes)!=1:raise RuntimeError('Unique eligible function required')
    node=nodes[0]
    source='\n'.join(raw.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    old='m.max_model_len in (132099, 327680)'
    if source.count(old)!=1:raise RuntimeError('Exact max_model_len guard anchor drift')
    source=source.replace(old,'m.max_model_len == 8192',1)
    scope={}
    exec(compile('from __future__ import annotations\n'+source,str(HERE/'profile.py')+':eligible','exec',dont_inherit=True),original.__globals__,scope)
    qualified=functools.update_wrapper(scope['eligible'],original)
    qualified._short_context_profile=PROFILE
    # Finish every validation before any binding mutation. Only eligibility
    # changes; scheduler/native/model/attention/operator functions are retained.
    aliases=[]
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('balanced_k4_20261115','balanced_k4_packet_20261115','cohort_window')) and getattr(module,'eligible',None) is original:
            aliases.append(module)
    overlay.eligible=qualified
    for module in aliases:module.eligible=qualified
    _STATE=dict(profile=PROFILE,max_model_len=8192,previous_service_limit=327680,
        actual_workload_input_tokens=4100,actual_workload_output_tokens=1024,
        maximum_actual_plus_speculative=4100+1024+4,
        explicit_opt_in='SYN_SHORT_CONTEXT=8192',
        compiled_eligible_sha256=hashlib.sha256(source.encode()).hexdigest(),
        manifest_sha256=hashlib.sha256((HERE/'source-manifest.json').read_bytes()).hexdigest(),
        alias_modules=[m.__name__ for m in aliases],
        service_allocation_only=True,hf_config_modified=False,rope_modified=False,
        scheduler_math_modified=False,attention_math_modified=False,
        packet_paths_modified=False,CUDA_initialized_by_adapter=False,
        GPU_qualified=False,performance_validated=False)
    assert_bindings()
    return _STATE

def assert_bindings():
    from balanced_k4_20261115 import overlay
    if _STATE is None or getattr(overlay.eligible,'_short_context_profile',None)!=PROFILE:
        raise RuntimeError('Short-context eligibility identity drift')
    for name,module in tuple(sys.modules.items()):
        if name.startswith(('balanced_k4_20261115','balanced_k4_packet_20261115','cohort_window')) and hasattr(module,'eligible') and module.eligible is not overlay.eligible:
            raise RuntimeError('Stale imported eligibility: '+name)
    return True

def status():
    assert_bindings()
    return _STATE

"""Explicit fresh-process activation; never called automatically."""
from pathlib import Path
import hashlib, json, sys
ROOT=Path(__file__).resolve().parent
_STATE=None
def verify_sources():
    m=json.loads((ROOT/'manifest.json').read_text())
    upstream=Path(m['upstream'])
    for base,key in [(upstream,'upstream_sha256'),(ROOT,'candidate_sha256')]:
        for rel,want in m[key].items():
            if hashlib.sha256((base/rel).read_bytes()).hexdigest()!=want:
                raise RuntimeError('Task4 attention source drift: '+str(base/rel))
    return m
def make_factory(original, manifest):
    from dataclasses import replace
    from flashinfer.jit.core import jit_spec_registry
    def factory():
        spec=original()
        expected=Path(manifest['upstream'])/'data/csrc/sparse_mla_sm120/prefill_dispatch.cu'
        if sum(Path(s)==expected for s in spec.sources)!=1:
            raise RuntimeError('Task4 attention dispatcher not found in JIT source list')
        sources=[ROOT/'csrc/prefill_dispatch.cu' if Path(s)==expected else s for s in spec.sources]
        includes=[ROOT/'include',expected.parent,*(spec.extra_include_dirs or [])]
        candidate=replace(spec,name=manifest['module_name'],sources=sources,extra_include_dirs=includes)
        jit_spec_registry.register(candidate)
        return candidate
    factory._task4_attention_l2=True
    return factory
def install():
    global _STATE
    if _STATE is not None:return dict(_STATE)
    m=verify_sources()
    from flashinfer.jit import mla as jit_mla
    from flashinfer.mla._sparse_mla_sm120 import _execution
    if _execution.get_sparse_mla_sm120_module.cache_info().currsize:
        raise RuntimeError('Install task4 attention L2 before any sparse-MLA module load')
    old=jit_mla.gen_sparse_mla_sm120_module
    if getattr(old,'_task4_attention_l2',False):raise RuntimeError('Already wrapped externally')
    new=make_factory(old,m);changed=[]
    for name,module in tuple(sys.modules.items()):
        if name.startswith('flashinfer') and getattr(module,'gen_sparse_mla_sm120_module',None) is old:
            module.gen_sparse_mla_sm120_module=new;changed.append(name)
    if _execution.gen_sparse_mla_sm120_module is not new:
        raise RuntimeError('Sparse-MLA execution factory identity not replaced')
    _STATE={'candidate':m['candidate'],'module_name':m['module_name'],'factory_modules':changed,
        'compiled_or_loaded_by_install':False,'GPU_validated':False}
    return dict(_STATE)

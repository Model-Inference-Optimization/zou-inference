"""Explicit JIT factory only. No automatic install or dependency mutation."""
from pathlib import Path
import hashlib, json
ROOT=Path(__file__).resolve().parent
def verify_sources():
    m=json.loads((ROOT/'manifest.json').read_text())
    ref=ROOT.parent/m['comparison_reference']/'manifest.json'
    if hashlib.sha256(ref.read_bytes()).hexdigest()!=m['comparison_reference_manifest_sha256']:
        raise RuntimeError('Frozen attention reference manifest drift')
    for root,key in [(Path(m['upstream']),'upstream_sha256'),(ROOT,'candidate_sha256')]:
        for rel,want in m[key].items():
            if hashlib.sha256((root/rel).read_bytes()).hexdigest()!=want:
                raise RuntimeError('Task4 attention-next source drift: '+str(root/rel))
    return m
def make_factory(original, manifest=None):
    from dataclasses import replace
    from flashinfer.jit.core import jit_spec_registry
    m=verify_sources() if manifest is None else manifest
    def factory():
        spec=original()
        expected=Path(m['upstream'])/'data/csrc/sparse_mla_sm120/prefill_dispatch.cu'
        if sum(Path(s)==expected for s in spec.sources)!=1:
            raise RuntimeError('Exactly one original prefill dispatcher required')
        sources=[ROOT/'csrc/prefill_dispatch.cu' if Path(s)==expected else s for s in spec.sources]
        includes=[ROOT/'include',expected.parent,*(spec.extra_include_dirs or [])]
        result=replace(spec,name=m['module_name'],sources=sources,extra_include_dirs=includes)
        jit_spec_registry.register(result)
        return result
    return factory

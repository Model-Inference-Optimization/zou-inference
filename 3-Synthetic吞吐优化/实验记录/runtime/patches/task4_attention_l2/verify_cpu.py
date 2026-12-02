"""CPU-only source and JIT-factory contract checks; no numerical GPU claim."""
from pathlib import Path
import ast, dataclasses, hashlib, importlib.util, json, sys, types
ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("candidate_integration",ROOT/"integration.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
manifest=mod.verify_sources()
spec=importlib.util.spec_from_file_location("candidate_prepare",ROOT/"prepare.py")
prep=importlib.util.module_from_spec(spec);spec.loader.exec_module(prep)
src=(Path(manifest["upstream"])/prep.HEADER_REL).read_text()
out=(ROOT/"include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh").read_text()
assert src.replace(prep.OLD,prep.NEW,1)==out
assert out.replace(prep.NEW,prep.OLD,1)==src
# Check copied launch headers recursively resolve our MG CUDA code.
cpp=(Path(manifest['upstream'])/'jit/cpp_ext.py').read_text()
body=cpp[cpp.index('def build_common_cflags('):cpp.index('def build_cflags(')]
assert body.index('if extra_include_dirs is not None:') < body.index('for sys_dir in system_includes:')
assert (ROOT/'csrc/prefill_dispatch.cu').read_text().count(str(ROOT/'include'))==1
for p in ROOT.glob("*.py"):ast.parse(p.read_text())
assert not any(n in sys.modules for n in ("torch","flashinfer"))
registry=[]
fake=types.ModuleType("flashinfer.jit.core")
fake.jit_spec_registry=types.SimpleNamespace(register=registry.append)
sys.modules["flashinfer.jit.core"]=fake
@dataclasses.dataclass
class FakeSpec:
    name:str
    sources:list
    extra_include_dirs:list
    extra_cuda_cflags:list
    extra_cflags:list
    needs_device_linking:bool=False
    post_load_adapter:object=None
up=Path(manifest["upstream"])/"data/csrc/sparse_mla_sm120"
original=FakeSpec("sparse_mla_sm120",[up/"decode_dispatch.cu",up/"prefill_dispatch.cu"],[],["-O3"],["-O3"])
factory=mod.make_factory(lambda:original,manifest);candidate=factory()
assert original.name=="sparse_mla_sm120"
assert original.sources[1]==up/"prefill_dispatch.cu"
assert candidate.name==manifest["module_name"]
assert candidate.sources==[up/"decode_dispatch.cu",ROOT/"csrc/prefill_dispatch.cu"]
assert candidate.extra_cuda_cflags==original.extra_cuda_cflags
assert candidate.extra_cflags==original.extra_cflags
assert candidate.needs_device_linking==original.needs_device_linking
assert candidate.post_load_adapter==original.post_load_adapter
assert candidate.extra_include_dirs[0]==ROOT/"include"
assert candidate.extra_include_dirs[1]==up
bad=dataclasses.replace(original,sources=[up/"decode_dispatch.cu"])
try:mod.make_factory(lambda:bad,manifest)()
except RuntimeError:pass
else:raise AssertionError("Missing source unexpectedly accepted")
# Local quoted includes are closed over task4's copied tree.
import re
include_root=ROOT/"include/flashinfer/attention/sparse_mla_sm120"
for p in include_root.rglob("*"):
    if p.is_file():
        for name in re.findall(r'#include\s+"([^"]+)"',p.read_text()):
            target=(p.parent/name).resolve()
            assert target.is_relative_to(include_root) and target.exists(),(p,name)
result={"status":"CPU_contract_passed","checks":["upstream_hashes","candidate_hashes","single_CUDA_semantic_edit","Python_AST","lazy_no_torch_import","separate_JIT_identity","single_dispatch_TU_replacement","compile_flags_preserved","original_spec_unchanged","missing_TU_rejected","quoted_include_closure"],
"GPU_tested":False,"service_activated":False,"module_name":manifest["module_name"]}
(ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

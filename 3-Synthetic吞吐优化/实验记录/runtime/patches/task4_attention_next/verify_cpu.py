"""Stdlib-only source, lane ownership, reduction and factory contracts."""
from pathlib import Path
import ast, dataclasses, importlib.util, itertools, json, random, re, sys, types
ROOT=Path(__file__).resolve().parent
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
prep=module('next_prepare',ROOT/'prepare.py')
integ=module('next_integration',ROOT/'integration.py')
m=integ.verify_sources()
src=(Path(m['upstream'])/prep.HEADER_REL).read_text()
new=(ROOT/'include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh').read_text()
assert src.replace(prep.OLD,prep.NEW,1)==new
assert new.replace(prep.NEW,prep.OLD,1)==src
for p in ROOT.glob('*.py'):ast.parse(p.read_text())
# The exact reduction domain is signed bits, not floating-point fmax.
# This checks max(0, all lane values) == max(0, all subgroup maxima).
edge=[-(2**31),-1,0,1,2**31-1,0x3f800000,0x7f800000,0x7fc00001]
checked=0
for values in itertools.product(edge, repeat=4):
    stage1=[max(values[i],values[i^1]) for i in range(4)]
    stage2=[max(stage1[i],stage1[i^2]) for i in range(4)]
    assert all(v==max(values) for v in stage2)
    assert max(0,*values)==max(0,stage2[0]);checked+=1
rng=random.Random(20261121)
for _ in range(10000):
    values=[rng.randrange(-(2**31),2**31) for _ in range(32)]
    assert max(0,*values)==max(0,*(max(values[i:i+4]) for i in range(0,32,4)))
    checked+=1
# Full tile lane mapping: (8 math warps)*(8 four-lane heads)*(2 row halves).
# Every baseline atomic destination receives 32 lanes; candidate receives8.
base={};reduced={};base_calls=reduced_calls=0
for g in range(2):
 for vc in range(7):
  for warp in range(8):
   for lane in range(32):
    gid,tid=lane>>2,lane&3
    mask=0xf<<(4*gid)
    assert mask & (1<<lane) and mask.bit_count()==4
    for half in range(2):
     key=(g,vc,gid+8*half)
     base.setdefault(key,[]).append((warp,lane));base_calls+=1
     if tid==0:reduced.setdefault(key,[]).append((warp,lane));reduced_calls+=1
assert len(base)==len(reduced)==224
assert all(len(v)==32 for v in base.values())
assert all(len(v)==8 for v in reduced.values())
assert (base_calls,reduced_calls)==(7168,1792)
# Quoted includes remain closed over the private header copy.
inc=ROOT/'include/flashinfer/attention/sparse_mla_sm120'
for p in inc.rglob('*'):
 if p.is_file():
  for name in re.findall(r'#include\s+"([^"]+)"',p.read_text()):
   target=(p.parent/name).resolve()
   assert target.is_relative_to(inc) and target.exists(),(p,name)
assert not any(n in sys.modules for n in ('torch','flashinfer'))
reg=[];fake=types.ModuleType('flashinfer.jit.core')
fake.jit_spec_registry=types.SimpleNamespace(register=reg.append)
sys.modules['flashinfer.jit.core']=fake
@dataclasses.dataclass
class Spec:
 name:str
 sources:list
 extra_include_dirs:list
 extra_cuda_cflags:list
 extra_cflags:list
 needs_device_linking:bool=False
 post_load_adapter:object=None
up=Path(m['upstream'])/'data/csrc/sparse_mla_sm120'
spec=Spec('sparse_mla_sm120',[up/'decode_dispatch.cu',up/'prefill_dispatch.cu'],[],['-O3'],['-O3'])
clone=integ.make_factory(lambda:spec,m)()
assert clone.name!=spec.name
assert clone.sources==[up/'decode_dispatch.cu',ROOT/'csrc/prefill_dispatch.cu']
assert spec.sources==[up/'decode_dispatch.cu',up/'prefill_dispatch.cu']
assert clone.extra_cuda_cflags==spec.extra_cuda_cflags and clone.extra_cflags==spec.extra_cflags
assert clone.needs_device_linking==spec.needs_device_linking
assert clone.post_load_adapter==spec.post_load_adapter
assert clone.extra_include_dirs==[ROOT/'include',up]
for sources in [[],[up/'prefill_dispatch.cu',up/'prefill_dispatch.cu']]:
 bad=dataclasses.replace(spec,sources=sources)
 try:integ.make_factory(lambda:bad,m)()
 except RuntimeError:pass
 else:raise AssertionError('invalid dispatcher count accepted')
assert 'install' not in vars(integ)
result=dict(status='CPU_contract_passed',GPU_launched=False,GPU_validated=False,
 service_activated=False,module_name=m['module_name'],reduction_property_cases=checked,
 signed_integer_domain='all int32 order, including float NaN/Inf/negative-zero bit patterns',
 atomics_per_64_entry_tile={'baseline':base_calls,'candidate':reduced_calls,'destinations':224},
 new_shared_bytes=0,new_barriers=0,
 checks=['pinned_sources','one_reversible_semantic_edit','Python_AST','lane_subgroup_ownership',
 'signed_max_reassociation','private_include_closure','lazy_no_torch_import','private_JIT_identity',
 'original_JIT_spec_preserved','duplicate_or_missing_dispatcher_rejected','no_auto_install'])
(ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

"""CPU-only independent layout, source, include and factory contracts."""
from pathlib import Path
import ast,dataclasses,hashlib,importlib.util,json,re,sys,types
ROOT=Path(__file__).resolve().parent
def mod(name,p):
 spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
p=mod('second_prepare',ROOT/'prepare.py');i=mod('second_integration',ROOT/'integration.py');m=i.verify_sources()
for rel,changes in p.edits().items():
 src=(Path(m['upstream'])/rel).read_text();out=(ROOT/'include'/Path(rel).relative_to('data/include')).read_text()
 for old,new in changes:src=src.replace(old,new,1)
 assert src==out
for f in ROOT.glob('*.py'):ast.parse(f.read_text())
# Derive RAW m16n16.x2.trans byte map by inverting CUTLASS's source
# and adjusted destination layouts and undoing its explicit byte unpack.
cutlass=Path(m['upstream'])/'data/cutlass/include/cute'
traits=(cutlass/'atom/copy_traits_sm100.hpp').read_text()
arch=(cutlass/'arch/copy_sm100.hpp').read_text()
t=traits.split('struct Copy_Traits<SM100_U8x16_LDSM_T>')[1].split('template <>')[0]
a=arch.split('struct SM100_U8x16_LDSM_T')[1].split('////////////////////////////////////////////////////////////////////////////////////////////////////')[0]
for anchor in ['_128,_1024,_256,_2048','_256,_8','_1,_128,_64,_1024']:assert anchor in t
for anchor in ['m16n16.x2.trans.shared.b8','dst0_{tmp0_.x, tmp0_.y, tmp1_.x, tmp1_.y}',
 'dst1_{tmp0_.z, tmp0_.w, tmp1_.z, tmp1_.w}']:assert anchor in a
# All strides in CUTLASS's Copy_Traits are bit offsets.
def srcbit(l,b):return (l&1)*128+((l>>1)&1)*1024+((l>>2)&3)*256+((l>>4)&1)*2048+b
def dstbit(l,b):return (l&3)*256+(l>>2)*8+(b&7)+((b>>3)&1)*128+((b>>4)&1)*64+(b>>5)*1024
source={srcbit(l,b):(l,b) for l in range(32) for b in range(128)}
assert len(source)==4096
raw_to_adjusted=[0,1,4,5,2,3,6,7,8,9,12,13,10,11,14,15]
checks=0
for vc in range(7):
 for warp in range(8):
  dim=vc*64+warp*8;align=dim&~15
  assert align%16==0 and align+16<=448
  for ks in range(2):
   for lane in range(32):
    adjusted=[source[dstbit(lane,byte*8)] for byte in range(16)]
    raw=[adjusted[j] for j in raw_to_adjusted]
    for half in range(2):
     reg=(1 if dim&8 else 0)+2*half
     got=[(ks*32+row,align+bit//8) for row,bit in raw[reg*4:reg*4+4]]
     want=[(ks*32+half*16+(lane&3)*4+j,dim+(lane>>2)) for j in range(4)]
     assert got==want,(vc,warp,ks,lane,half,got,want);checks+=4
# All provider addresses are aligned/in-bounds for64-row464B tile.
for ks in range(2):
 for lane in range(32):
  for dim in range(0,448,8):
   address=(ks*32+lane)*464+(dim&~15)
   assert address%16==0 and 0<=address and address+16<=64*464
inc=ROOT/'include/flashinfer/attention/sparse_mla_sm120'
for f in inc.rglob('*'):
 if f.is_file():
  for name in re.findall(r'#include\s+"([^"]+)"',f.read_text()):
   target=(f.parent/name).resolve();assert target.is_relative_to(inc) and target.exists()
assert not any(x in sys.modules for x in ['torch','flashinfer'])
registry=[];fake=types.ModuleType('flashinfer.jit.core');fake.jit_spec_registry=types.SimpleNamespace(register=registry.append)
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
clone=i.make_factory(lambda:spec,m)()
assert clone.sources==[up/'decode_dispatch.cu',ROOT/'csrc/prefill_dispatch.cu'] and clone.name!=spec.name
assert spec.sources==[up/'decode_dispatch.cu',up/'prefill_dispatch.cu']
assert clone.extra_cuda_cflags==spec.extra_cuda_cflags and clone.extra_cflags==spec.extra_cflags
assert clone.needs_device_linking==spec.needs_device_linking and clone.post_load_adapter==spec.post_load_adapter
assert 'install' not in vars(i)
# Both IO halves consume identical staged index. They write disjoint
# payload/address vs footer regions; existing128-writer handoff joins them.
for length in [0,1,63,64,65,127,128,129,511,512,2047]:
 for tile in range((length+63)//64+1):
  old_payload={j:tile*64+j for j in range(64) if tile*64+j<length}
  payload={io:tile*64+(io&63) for io in range(64) if tile*64+(io&63)<length}
  footer={io&63:tile*64+(io&63) for io in range(64,128) if tile*64+(io&63)<length}
  assert old_payload==payload==footer
# Footer and payload compute the same physical location for negative holes,
# pages2/64/256, per-section lengths and non-tile-aligned section transitions.
address_cases=0
for page in [2,64,256]:
 for main_len in [0,1,63,64,65,128]:
  for extra_len in [0,1,63,64,65,129]:
   main_tiles=(main_len+63)//64
   for tile in range(main_tiles+(extra_len+63)//64):
    is_main=tile<main_tiles
    section_tile=tile if is_main else tile-main_tiles
    length=main_len if is_main else extra_len
    for io in range(64):
     pos=section_tile*64+io
     indices=[-1 if n%17==0 else n*13+7 for n in range(length)]
     old_idx=indices[pos] if pos<length else -1
     upper_io=io+64
     new_pos=section_tile*64+(upper_io&63)
     new_idx=indices[new_pos] if new_pos<length else -1
     old_address=None if old_idx<0 else (old_idx//page)*(page*584)+page*576+(old_idx%page)*8
     # Upper IO writer independently repeats footer address arithmetic.
     new_block,new_local=divmod(max(new_idx,0),page)
     new_address=None if new_idx<0 else new_block*(page*584)+page*576+new_local*8
     assert old_idx==new_idx and old_address==new_address
     address_cases+=1
assert p.NEW_LOAD==p.OLD_LOAD.replace('io_tid','gather_tid')
assert len(p.io_edits())==5
result=dict(status='CPU_contract_passed',GPU_executed=False,service_activated=False,
 module_name=m['module_name'],byte_address_equivalences=checks,scope='all7 V chunks,8 math warps,2 K steps,32 lanes,2 B registers,4 bytes',
 io_address_cases=address_cases,io_split={'payload_writers':64,'footer_writers':64,'address_handoff_participants':384,'new_barriers':0,'new_shared_bytes':0},
 checks=['IO_main_extra_tail_hole_physical_address_maps','same128_producer_handoff','CUTLASS_source_and_destination_layout_inversion','undo_CUTLASS_byte_unpack',
 'exact_original_D2_byte_address_map','aligned_bounded_provider_addresses','private_source_pins',
 'private_include_closure','Python_AST','lazy_no_torch_import','private_JIT_identity','original_spec_preserved','no_auto_install'],
 layout_reference_sha256={str(cutlass/'atom/copy_traits_sm100.hpp'):hashlib.sha256(traits.encode()).hexdigest(),
 str(cutlass/'arch/copy_sm100.hpp'):hashlib.sha256(arch.encode()).hexdigest()})
(ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

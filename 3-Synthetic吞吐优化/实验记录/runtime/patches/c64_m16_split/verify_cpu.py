"""CPU-only source, branch, phase-constructor, scratch and closure checks."""
from __future__ import annotations
import ast,copy,hashlib,importlib,importlib.util,itertools,json,sys,types
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=HERE.parent/'packed_fp8_transport_research/fused'
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
class BlockGPU:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in ('torch','vllm','b12x','cutlass','cuda','triton'):
            raise RuntimeError('GPU/dependency import blocked: '+fullname)
sys.meta_path.insert(0,BlockGPU())
sys.path.insert(0,str(HERE.parent))
from c64_m16_split import policy,integration
checks=0
# Exact manifest/pins, every generated source parses without importing GPU code.
integration.verify_sources();checks+=1
for p in HERE.glob('*.py'):compile(p.read_text(),str(p),'exec');checks+=1
base=dict(num_tokens=256,routed_rows=1536,num_experts=64,k=4096,n=2048,num_topk=6,
    quant_mode='w4a8_mx',activation='silu',planned_tile_m=16,deterministic_output=False)
for key,values in dict(num_tokens=[1,128,255,256,320,321,640],num_experts=[1,64,256],
    k=[2048,4096,8192],n=[1024,2048,4096],num_topk=[5,6,8],
    quant_mode=['nvfp4','w4a8_mx','w4a8_nvfp4'],activation=['silu','relu2'],
    planned_tile_m=[16,32,64,128],deterministic_output=[False,True]).items():
    for value in values:
        kw=dict(base);kw[key]=value
        if key=='num_tokens':kw['routed_rows']=value*6
        got=policy.selected(**kw)
        expected=(kw['num_tokens'] in (256,320) and kw['routed_rows']==kw['num_tokens']*6
            and (kw['num_experts'],kw['k'],kw['n'],kw['num_topk'])==(64,4096,2048,6)
            and kw['quant_mode']=='w4a8_mx' and kw['activation']=='silu'
            and kw['planned_tile_m']==16 and not kw['deterministic_output'])
        assert got==expected;checks+=1
# The actual two private frontend predicates use the same scope.
source=ast.parse((HERE/'packet_impl.py').read_text())
functions={n.name:n for n in source.body if isinstance(n,ast.FunctionDef)}
ns={'_c64_selected':policy.selected,'_c64_can_materialize':policy.can_materialize,
    '_C64_BASE_DENSE':lambda **kw:False,'_C64_BASE_MATERIALIZE':lambda **kw:False}
module=ast.Module(body=[functions[n] for n in ['_w4a8_dynamic_dense_candidate','_w4a8_dynamic_materialized_enabled']],type_ignores=[])
exec(compile(ast.fix_missing_locations(module),'<private-predicates>','exec'),ns)
for rows in (256,320):
    dense={k:v for k,v in base.items() if k not in ('num_tokens','num_topk')};dense['routed_rows']=rows*6
    assert ns['_w4a8_dynamic_dense_candidate'](**dense)
    for prepared,shared in itertools.product((False,True),repeat=2):
        kw=dict(dense,num_tokens=rows,w4a8_repacked=prepared,share_input_across_experts=shared)
        assert ns['_w4a8_dynamic_materialized_enabled'](**kw)==(prepared and shared);checks+=1
# Actual native phase __init__ bodies with no CuTe decorators/imports.
def phase_class(path,name):
    tree=ast.parse(path.read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name==name)
    selected=[]
    for n in cls.body:
        if isinstance(n,ast.Assign):selected.append(n)
        elif isinstance(n,ast.FunctionDef) and n.name=='__init__':selected.append(n)
    node=ast.ClassDef(name=name,bases=[],keywords=[],body=selected,decorator_list=[])
    mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])
    env={'SITU':'situ'};exec(compile(ast.fix_missing_locations(mod),str(path)+'::cpu','exec'),env)
    return env[name]
P1=phase_class(HERE.parent/'materialized_fc1_regquant_20261115/phase1_register.py','W4A8MaterializedPhase1Kernel')
P2=phase_class(SITE/'b12x/moe/_shared/kernels/w4a8_phase2.py','W4A8MaterializedPhase2Kernel')
for phase in [P1(source_tile_m=16,num_topk=6),P2(source_tile_m=16)]:
    assert phase.tile_m==16 and phase.source_tile_m==16 and phase.source_halves==1
    assert phase.shared_bytes>0;checks+=1
assert P1(source_tile_m=16,num_topk=6).task3_register_epilogue;checks+=1
# Execute actual selected dynamic constructor assignments up to split phase creation.
tree=ast.parse((HERE/'packet_dynamic.py').read_text());cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='MoEDynamicKernelBackend')
init=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='__init__')
wanted={'w4a8_m1_materialized','w4a8_m16_materialized','w4a8_m128_materialized','w4a8_m64_materialized',
 'c64_m16_plain_split','w4a8_split_materialized','external_materialized_fc1','external_materialized_fc2'}
assigned=[n for n in init.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Attribute) and t.attr in wanted for t in n.targets)]
assert len(assigned)==len(wanted)
for shared,materialized,direct,n64 in itertools.product((False,True),repeat=4):
    obj=types.SimpleNamespace(w4a8_repacked=True,w4a8_n64_repacked=n64,w4a8_n64_tail=False,
        materialize_intermediate=materialized,direct_routing=direct,nvfp4_split_materialized=False)
    env=dict(self=obj,quant_recipe='w4a8_mx',mma_tiler_mn=(16,128),share_input_across_experts=shared,
        direct_routing=direct,external_route_plan=False,deterministic_output=False,num_topk=6)
    exec(compile(ast.fix_missing_locations(ast.Module(body=assigned,type_ignores=[])),'<split-assignments>','exec'),env)
    assert obj.c64_m16_plain_split==(shared and materialized and not direct and not n64)
    if obj.c64_m16_plain_split:assert obj.external_materialized_fc1 and obj.external_materialized_fc2
    checks+=1
# Prove body unchanged outside the one reviewed constructor segment.
base_ast=ast.parse((BASE/'packet_dynamic.py').read_text())
base_cls=next(n for n in base_ast.body if isinstance(n,ast.ClassDef) and n.name=='MoEDynamicKernelBackend')
for n in cls.body:
    if isinstance(n,ast.FunctionDef) and n.name!='__init__':
        old=next(o for o in base_cls.body if isinstance(o,ast.FunctionDef) and o.name==n.name)
        assert ast.dump(n,include_attributes=False)==ast.dump(old,include_attributes=False);checks+=1
# Native W4A8 workspace allocation always reserves full intermediate, no phantom buffer.
impl_native=ast.parse((SITE/'b12x/moe/fused_moe/_impl.py').read_text())
alloc=next(n for n in ast.walk(impl_native) if isinstance(n,ast.If)
    and ast.unparse(n.test)=="_is_w4a8_quant_mode(quant_mode)"
    and any(isinstance(z,ast.Name) and z.id=='materialized_intermediate_bytes' for z in ast.walk(n)))
bytesfn=next(n for n in impl_native.body if isinstance(n,ast.FunctionDef) and n.name=='_dynamic_materialized_intermediate_bytes')
bytesfn.decorator_list=[]
env={'align_up':lambda x,a:(x+a-1)//a*a,'_is_w4a8_quant_mode':lambda x:x=='w4a8_mx'}
exec(compile(ast.fix_missing_locations(ast.Module(body=[bytesfn],type_ignores=[])),'<native-bytes>','exec'),env)
for tiles in (1,16,64,96,183,256):
    env.update(quant_mode='w4a8_mx',dynamic_rows_padded=tiles*16,dynamic_kernel_n=2048)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[alloc],type_ignores=[])),'<native-allocate>','exec'),env)
    assert env['materialized_intermediate_bytes']==tiles*16*2112;checks+=1
# Real native token-major producer and phase1 token-map gather are source witnesses.
text=(HERE/'packet_dynamic.py').read_text()
assert 'token_idx * output_bytes_per_row' in text and 'self.materialize_intermediate' in text
phase1=(HERE.parent/'materialized_fc1_regquant_20261115/phase1_register.py').read_text()
assert 'tok = token_map[physical_row_base + row].to(Int32)' in phase1
assert 'Int64(tok) * Int64(words_per_token)' in phase1
checks+=3
# Generated public run wrapper genuinely falls back unsupported bindings.
ns={'__name__':'c64_m16_split.packet_impl','_c64_selected':policy.selected,'_C64_COUNTS':{},
 '_run_prequant_candidate':lambda **kw:'candidate'}
from collections import Counter
ns['_C64_COUNTS']=Counter();oldorig=integration._ORIGINAL_EXECUTE
integration._ORIGINAL_EXECUTE=lambda **kw:'native'
exec(compile(ast.fix_missing_locations(ast.Module(body=[functions['run_prequant']],type_ignores=[])),'<dispatch-wrapper>','exec'),ns)
for rows,tile,live,expected in [(256,16,256,'candidate'),(320,16,320,'candidate'),(128,16,128,'native'),
                              (256,32,256,'native'),(256,16,255,'native')]:
    plan=types.SimpleNamespace(routed_rows=rows*6,num_topk=6,weight_E=64,k=4096,n=2048,quant_mode='w4a8_mx',
        activation='silu',execution=types.SimpleNamespace(tile_m=tile),deterministic_output=False)
    b=types.SimpleNamespace(execution_plan=plan,a=types.SimpleNamespace(shape=(live,4096)))
    assert ns['run_prequant'](binding=b,task3_input_scales=None,task3_expert_map=None)==expected;checks+=1
integration._ORIGINAL_EXECUTE=oldorig
# Test actual closure-cell rebinding incl shared warmup/apply cell, no modules patched.
def maker(execute):
    def run_fields():return execute()
    def apply():return run_fields()
    def warmup():return run_fields()
    return apply,warmup
old=lambda:'old';new=lambda:'new';apply,warmup=maker(old)
assert integration.replace_execute_cell(apply,old,new)
assert apply()=='new' and warmup()=='new'
assert not integration.replace_execute_cell(warmup,old,new);checks+=3
# Namespaces and explicit key provenance avoid stale memo collisions.
assert 'c64_m16_split::dynamic_launch' in (HERE/'packet_impl.py').read_text()
assert 'torch.ops.c64_m16_split.dynamic_launch' in (HERE/'packet_impl.py').read_text()
assert '_C64_SOURCE_KEY' in (HERE/'packet_impl.py').read_text();checks+=3
assert not any(n.split('.')[0] in ('torch','vllm','b12x','cutlass','cuda','triton') for n in sys.modules)
evidence={'passed':True,'CPU_only':True,'checks':checks,'GPU_initialized':False,'GPU_qualified':False,
 'full_model_quality_established':False,'rows':[256,320],'native_workspace_full_extent':True,
 'actual_phase_constructors':'M16 FP8 intermediate/sourceM16 fullK phase2',
 'scope':'source/AST/CPU planning and closure wiring; no compiled GPU/numerical evidence'}
(HERE/'cpu-evidence.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence))

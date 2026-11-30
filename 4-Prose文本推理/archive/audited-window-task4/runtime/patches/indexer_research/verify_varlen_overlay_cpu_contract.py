"""CPU-only contract and AST checks. Does not import torch/vLLM or launch GPU work."""
from __future__ import annotations
import copy
import hashlib
import importlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import sm120_varlen_overlay_core as core
from sm120_varlen_b12x_ep0_k3 import plan_k3_rows, zero_query_shape

ROOT = Path(__file__).parent
config = NS(
    model_config=NS(hf_config=NS(architectures=["DeepseekV4ForCausalLM"], index_head_dim=128,index_n_heads=64,index_topk=512)),
    parallel_config=NS(tensor_parallel_size=1,data_parallel_size=4,enable_expert_parallel=False,enable_eplb=False,decode_context_parallel_size=1,prefill_context_parallel_size=1),
    attention_config=NS(indexer_kv_dtype="fp8"),
    kernel_config=NS(moe_backend="b12x"),
    speculative_config=NS(method="dspark",num_speculative_tokens=3,enable_adaptive_verification=False),
)
assert core.eligible_config(config)
rejects=[
    ("parallel_config","enable_expert_parallel",True),
    ("parallel_config","data_parallel_size",1),
    ("parallel_config","tensor_parallel_size",4),
    ("parallel_config","enable_eplb",True),
    ("parallel_config","decode_context_parallel_size",2),
    ("parallel_config","prefill_context_parallel_size",2),
    ("speculative_config","num_speculative_tokens",5),
    ("speculative_config","enable_adaptive_verification",True),
    ("speculative_config","method","mtp"),
    ("attention_config","indexer_kv_dtype","mxfp4"),
    ("kernel_config","moe_backend","cutlass"),
]
for parent,key,value in rejects:
    other=copy.deepcopy(config)
    setattr(getattr(other,parent),key,value)
    assert not core.eligible_config(other), (parent,key,value)
assert not core.eligible_config(NS())
resolved=copy.deepcopy(config)
resolved.attention_config=NS(indexer_kv_dtype=None,resolve_indexer_kv_dtype=lambda default: default)
assert core.eligible_config(resolved)

uniform=plan_k3_rows([4,4],[132096,131072])
assert [a['width'] for a in uniform['atoms']]==[2,2,2,2]
ragged=plan_k3_rows([0,1,3,4,2],[0,129,257,513,263],padded_rows=16)
assert ragged['real_rows']==10
for a in ragged['atoms']:
    rows=ragged['rows'][a['start']:a['start']+a['width']]
    assert len({r['owner'] for r in rows})==1
    assert a['kernel_context_len']==rows[-1]['context_len']
assert len({r['owner'] for r in ragged['rows'][10:]})==6
shape=zero_query_shape(3,12)
assert shape['q_shape']==(1,1,64,128) and shape['seq_lens']==[[0]]
assert shape['indices']==[3] and not shape['kernel_has_kv_work']

class Buffer:
    def __init__(self,data,owner=None,ids=None):
        self.data=data if owner is None else owner.data
        self.ids=list(range(len(data))) if ids is None else ids
    def __getitem__(self,index):
        return Buffer([],self,self.ids[index])
    def fill_(self,value):
        for i in self.ids:
            if isinstance(self.data[i],list): self.data[i][:]=[value]*len(self.data[i])
            else: self.data[i]=value
        return self
    def zero_(self): return self.fill_(0)
    def values(self): return [self.data[i] for i in self.ids]

fixture="""class DeepseekV32IndexerMetadataBuilder:
    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        num_decodes = common_attn_metadata.num_decodes
        num_decode_tokens = common_attn_metadata.num_decode_tokens
        if num_decodes > 0:
            decode_indices = None
            if self.supports_varlen:
                if num_decode_tokens == 0:
                    raise AssertionError("original empty metadata ABI")
                return ("nonempty", num_decode_tokens, fast_build)
            else:
                return ("stock", num_decode_tokens, fast_build)
            return dict(seq_lens=seq_lens.values(), block_table=block_table.values(),
                decode_lens=decode_lens.values(), indices=decode_indices.values(),
                per_req=self.per_req_decode_lens_buffer[:num_decodes].values(),
                padding=requires_padding, public_tokens=num_decode_tokens)
        return "no_decode"
"""
namespace={}
exec(compile(fixture,"<fixture>","exec"),namespace)
cls=namespace[core.BUILDER]
patched=core.compile_patched_build(fixture,cls.build,"<patched-fixture>")
b=cls(); b.supports_varlen=True; b.vllm_config=config
b.decode_seq_lens_buffer=Buffer([99]*8)
b.expanded_block_table_buffer=Buffer([[99]*4 for _ in range(8)])
b.decode_lens_buffer=Buffer([99]*8)
b.decode_indices_buffer=Buffer([99]*8)
b.per_req_decode_lens_buffer=Buffer([99]*8)
empty=patched(b,0,NS(num_decodes=3,num_decode_tokens=0))
assert empty==dict(seq_lens=[0],block_table=[[0]*4],decode_lens=[1],indices=[3],per_req=[0,0,0],padding=False,public_tokens=0)
assert b.per_req_decode_lens_buffer.data[3:]==[99]*5
assert patched(b,0,NS(num_decodes=2,num_decode_tokens=8),True)==("nonempty",8,True)
assert patched(b,0,NS(num_decodes=0,num_decode_tokens=0))=="no_decode"
b.supports_varlen=False
assert patched(b,0,NS(num_decodes=3,num_decode_tokens=0))==("stock",0,False)
for changed in [fixture.replace(core.SOURCE_BEFORE,core.SOURCE_BEFORE+core.SOURCE_BEFORE),fixture.replace(core.BUILDER,"OtherBuilder")]:
    try: core.patched_build_ast(changed)
    except (RuntimeError,SyntaxError,IndentationError): pass
    else: raise AssertionError("ambiguous/missing AST must fail")

calls=[]
def original(self,*args,**kwargs): calls.append('original'); return args,kwargs
def replacement(self,*args,**kwargs): calls.append('patched'); return args,kwargs
wrapped=core.make_build_wrapper(original,replacement,lambda:True)
assert wrapped(b,1,fast_build=True)==((1,),{'fast_build':True}) and calls[-1]=='patched'
b.vllm_config=copy.deepcopy(config);b.vllm_config.parallel_config.enable_expert_parallel=True
wrapped(b,2);assert calls[-1]=='original'
b.vllm_config=config
core.make_build_wrapper(original,replacement,lambda:False)(b,3);assert calls[-1]=='original'

with tempfile.TemporaryDirectory(prefix='varlen-cpu-',dir=ROOT) as directory:
    root=Path(directory); p=root/core.INDEXER;p.parent.mkdir(parents=True);p.write_text('audited')
    hashes={core.INDEXER:hashlib.sha256(b'audited').hexdigest()}
    assert core.verify_sources(root,hashes)==hashes
    p.write_text('changed')
    try: core.verify_sources(root,hashes)
    except RuntimeError: pass
    else: raise AssertionError('source drift must fail')

hook_worker=NS(device=NS(type="cuda"),model_runner=NS(),vllm_config=config,rank=2)
assert core.validate_worker_hook(hook_worker)["phase"]=="post_device_init_pre_model_load"
assert core.validate_worker_hook(hook_worker)["rank"]==2
for field,value in [("model",object()),("model_state",object()),("attn_groups",[[object()]]),("cudagraph_manager",object())]:
    worker=copy.deepcopy(hook_worker);setattr(worker.model_runner,field,value)
    try: core.validate_worker_hook(worker)
    except RuntimeError: pass
    else: raise AssertionError(("late hook must reject",field))
for worker in [NS(device=NS(type="cpu"),model_runner=NS(),vllm_config=config),NS(device=NS(type="cuda"),vllm_config=config)]:
    try: core.validate_worker_hook(worker)
    except RuntimeError: pass
    else: raise AssertionError("uninitialized/non-CUDA hook must reject")

profiles=[]
for module_name, venv in [
    ('sm120_varlen_b12x_ep0_k3_v033','vllm-0.33.0'),
    ('sm120_varlen_b12x_ep0_k3_nightly_be47189f3','vllm-nightly-be47189f3'),
]:
    if not (ROOT/(module_name+'.py')).exists(): continue
    profile=importlib.import_module(module_name)
    vllm_root=ROOT.parents[2]/'runtime'/'venvs'/venv/'lib/python3.12/site-packages/vllm'
    hashes=core.verify_sources(vllm_root,profile.EXPECTED_SOURCES)
    source=(vllm_root/core.INDEXER).read_text()
    tree=core.patched_build_ast(source)
    compile(tree,str(vllm_root/core.INDEXER)+':cpu-ast-check','exec')
    profiles.append({'profile':profile.PROFILE,'source_files':len(hashes),'AST_compile':True})
assert 'torch' not in sys.modules and 'vllm' not in sys.modules
print({'passed':True,'config_reject_cases':len(rejects),'zero_query_branch_executed':True,'nonempty_and_fallback_executed':True,'source_hash_profiles':profiles,'worker_lifecycle_reject_cases':6,'GPU_or_model_validation':False})

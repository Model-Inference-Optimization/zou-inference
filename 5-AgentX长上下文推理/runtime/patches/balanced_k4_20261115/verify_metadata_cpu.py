"""CPU-only: execute pinned native catalogue/DP and actual metadata kernel bodies.
No vLLM import, CUDA initialization, model loading, service control or GPU probe.
"""
from __future__ import annotations
import ast,bisect,copy,enum,importlib.util,itertools,json,sys
from collections import defaultdict
from dataclasses import dataclass,replace
from pathlib import Path
from types import SimpleNamespace as S,ModuleType,MethodType
import torch
HERE=Path(__file__).resolve().parent
V=HERE.parents[1]/"venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"
spec=importlib.util.spec_from_file_location("task3_varlen_candidate",HERE/"overlay.py")
overlay=importlib.util.module_from_spec(spec);spec.loader.exec_module(overlay)
overlay.verify_sources(V);core=overlay.load_core()
ns={"__name__":__name__,"torch":torch,"enum":enum,"bisect":bisect,
    "dataclass":dataclass,"replace":replace,"defaultdict":defaultdict,
    "product":itertools.product,"groupby":itertools.groupby,"cdiv":lambda a,b:(a+b-1)//b,
    "get_pp_group":lambda:S(is_first_rank=True,is_last_rank=True),
    "current_platform":S(get_global_graph_pool=lambda:None),
    "is_breakable_cudagraph_enabled":lambda c:False}

def nodes(path,names,cls=None):
    tree=ast.parse((V/path).read_text())
    scope=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls).body if cls else tree.body
    return [copy.deepcopy(n) for n in scope if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
def execute(items,path,namespace=ns):
    mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*items],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),str(V/path),"exec"),namespace)

execute(nodes("config/compilation.py",{"CUDAGraphMode","decode_cudagraph_capture_shapes",
 "decode_cudagraph_capture_max_tokens","varlen_decode_cudagraph_capture_grid"}),"config/compilation.py")
execute(nodes("v1/worker/ubatch_utils.py",{"get_num_ubatches","check_ubatch_thresholds"}),"v1/worker/ubatch_utils.py")
execute(nodes("config/vllm.py",{"get_varlen_decode_cudagraph_token_sizes"},"VllmConfig"),"config/vllm.py")
cgfile="v1/worker/gpu/cudagraph_utils.py"
execute(nodes(cgfile,{"BatchExecutionDescriptor","_is_compatible"}),cgfile)
methods=nodes(cgfile,{"__init__","_build_lora_dispatch_map","_resolve_effective_loras",
 "_maybe_ubatch_twin","_init_candidates","dispatch"},"CudaGraphManager")
cl=ast.ClassDef(name="CudaGraphManager",bases=[],keywords=[],body=methods,decorator_list=[])
execute([cl],cgfile)
Mode=ns["CUDAGraphMode"];Manager=ns["CudaGraphManager"];Desc=ns["BatchExecutionDescriptor"]
execute(nodes("v1/worker/utils.py",{"is_uniform_query_len","get_uniform_decode_token_count"}),"v1/worker/utils.py")
uniform=ns["get_uniform_decode_token_count"]

cfg=S(model_config=S(max_model_len=132099,hf_text_config=S(architectures=["DeepseekV4ForCausalLM"],index_head_dim=128,index_n_heads=64,index_topk=512)),
 parallel_config=S(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,
 enable_expert_parallel=True,enable_dbo=True,all2all_backend="allgather_reducescatter",
 enable_eplb=False,enable_fault_tolerance=False,decode_context_parallel_size=1,
 prefill_context_parallel_size=1,dbo_decode_token_threshold=256,dbo_prefill_token_threshold=256,
 use_ubatching=True,num_ubatches=2),
 speculative_config=S(method="dspark",num_speculative_tokens=4,enable_adaptive_verification=False,prefill_context_kv_only=False),
 attention_config=S(resolve_indexer_kv_dtype=lambda x:x),kernel_config=S(moe_backend="b12x"),
 scheduler_config=S(max_num_seqs=32,max_num_batched_tokens=8576),lora_config=None,
 cache_config=S(use_kda_recoverssm=False),uniform_decode_query_len=5,performance_mode="throughput",
 compilation_config=S(prefill_cudagraph_capture_token_sizes=[],decode_cudagraph_capture_request_sizes=list(range(1,33)),
 max_decode_cudagraph_capture_requests=32,max_decode_cudagraph_capture_tokens=160,max_cudagraph_capture_size=160))
cfg.get_varlen_decode_cudagraph_token_sizes=MethodType(ns["get_varlen_decode_cudagraph_token_sizes"],cfg)
assert overlay.eligible(cfg)
old_threshold=cfg.parallel_config.dbo_decode_token_threshold
cfg.parallel_config.dbo_decode_token_threshold=128
assert overlay.eligible(cfg)
cfg.parallel_config.dbo_decode_token_threshold=old_threshold
for group,key,value in [
 ("speculative_config","enable_adaptive_verification",True),("parallel_config","enable_dbo",False),
 ("parallel_config","enable_expert_parallel",False),("scheduler_config","max_num_seqs",33),
 ("parallel_config","dbo_decode_token_threshold",64),("model_config","max_model_len",132096)]:
    obj=getattr(cfg,group);old=getattr(obj,key);setattr(obj,key,value)
    assert not overlay.eligible(cfg),(group,key)
    setattr(obj,key,old)

base=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{5:32},ubatch_runner=object())
candidate=Manager.__new__(Manager)
overlay.make_manager_init(Manager.__init__)(candidate,cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{5:32},ubatch_runner=object())
draft=Manager(cfg,torch.device("cpu"),Mode.FULL_DECODE_ONLY,{4:32})
for m in (base,candidate,draft):m._graphs_captured=True
assert candidate.varlen_decode and not base.varlen_decode and not draft.varlen_decode
catalogue=candidate._capture_descs[Mode.FULL]
assert all(d.max_query_len==5 and d.uniform_token_count is None and d.num_ubatches==1 for d in catalogue)

dispatch_cases=0
native_misses=0
for n in range(1,33):
    for total in range(n,5*n+1):
        maxq=min(5,total-n+1)
        u=uniform(n,total,maxq,True)
        desc=candidate.dispatch(n,total,u,0,maxq)
        assert desc.cg_mode==Mode.FULL and desc.num_tokens>=total and desc.num_reqs>=n
        if base.dispatch(n,total,u,0,maxq).cg_mode==Mode.NONE:native_misses+=1
        dispatch_cases+=1
for kwargs in [
 dict(num_reqs=32,num_tokens=160,uniform_token_count=None,num_active_loras=0,max_query_len=None),
 dict(num_reqs=32,num_tokens=160,uniform_token_count=None,num_active_loras=0,max_query_len=6),
 dict(num_reqs=32,num_tokens=160,uniform_token_count=None,num_active_loras=0,max_query_len=5,num_ubatches=2),
 dict(num_reqs=33,num_tokens=160,uniform_token_count=None,num_active_loras=0,max_query_len=5),
 dict(num_reqs=32,num_tokens=161,uniform_token_count=None,num_active_loras=0,max_query_len=5)]:
    assert candidate.dispatch(**kwargs).cg_mode==Mode.NONE

# Execute unmodified native DP consensus against every rank in each tail/mixed case.
dpfile="v1/worker/gpu/dp_utils.py"
execute(nodes(dpfile,{"DPSyncState","sync_cudagraph_and_dp_padding","dispatch_cg_and_sync_dp"}),dpfile)
ns["should_skip_dp_coordination"]=lambda:False
Sync=ns["DPSyncState"]
dp_cases=[
 [(9,43,5),(8,42,5),(7,36,5),(6,34,5)],
 [(8,39,5),(8,38,5),(5,21,5),(4,18,5)],
 [(32,160,5)]*4,[(1,1,1),(2,3,2),(16,79,5),(32,159,5)],
 [(32,8576,None)]*4,[(32,4220,None),(32,160,5),(32,160,5),(32,160,5)]]
dp_count=0
for case in dp_cases:
    matrix=torch.zeros((7,4),dtype=torch.int32)
    for rank,(n,t,q) in enumerate(case):
        u=uniform(n,t,q,True) if q else None
        d=candidate.dispatch(n,t,u,0,q)
        matrix[:,rank]=torch.tensor([t,d.cg_mode.value,u or 0,q or -1,1,n,0])
    ns["get_dp_group"]=lambda:S(cpu_all_reduce_=lambda tensor:tensor.copy_(matrix))
    pure=all(q is not None for n,t,q in case)
    descs=[]
    for rank,(n,t,q) in enumerate(case):
        d,sync=ns["dispatch_cg_and_sync_dp"](candidate,n,t,int(matrix[2,rank]) or None,
            4,rank,max_query_len=q,parallel_config=cfg.parallel_config,allow_ubatching=True,
            uniform_decode=int(matrix[2,rank])==5)
        assert (d.cg_mode==Mode.FULL)==pure
        if pure:
            assert d.num_ubatches==1 and not sync.eager and d.max_query_len==5
            assert len(set(sync.num_tokens_across_dp.tolist()))==1
        elif all(t>=256 for n,t,q in case):assert d.num_ubatches==2
        else:assert d.num_ubatches==1
        descs.append(d);dp_count+=1
    if pure:assert len({(d.cg_mode,d.num_tokens,d.num_reqs) for d in descs})==1
# Native DSpark creates fresh fixed-K4 graph agreement even from eager target.
execute(nodes("v1/worker/gpu/spec_decode/speculator.py",{"_build_uniform_batch_dp_sync"},"DraftModelSpeculator"),
        "v1/worker/gpu/spec_decode/speculator.py")
draft_sync,num_batch=ns["_build_uniform_batch_dp_sync"](None,Sync(torch.tensor([34,32,26,24]),None,4,True,9),6,4)
assert not draft_sync.eager and draft_sync.uniform_token_count==4 and num_batch==36
assert draft.dispatch(6,num_batch,4,0,4).cg_mode==Mode.FULL

# Execute actual Triton kernel bodies with CPU tensor-backed pointer/load/store.
class Ptr:
    def __init__(self,buf,offset=0):self.buf=buf.reshape(-1);self.offset=torch.as_tensor(offset)
    def __add__(self,x):return Ptr(self.buf,self.offset+x)
class TL:
    int32=torch.int32;int64=torch.int64;pid=0
    @staticmethod
    def program_id(axis):return torch.tensor(TL.pid,dtype=torch.int32)
    @staticmethod
    def arange(a,b):return torch.arange(a,b,dtype=torch.int64)
    @staticmethod
    def full(shape,v,dtype):return torch.full(shape,v,dtype=dtype)
    @staticmethod
    def sum(t,axis):return t.sum(axis)
    @staticmethod
    def minimum(a,b):return torch.minimum(a,torch.as_tensor(b))
    @staticmethod
    def where(mask,a,b):return torch.where(torch.as_tensor(mask),torch.as_tensor(a),torch.as_tensor(b))
    @staticmethod
    def load(ptr,mask=True,other=0):
        idx,mask=torch.broadcast_tensors(ptr.offset,torch.as_tensor(mask))
        out=torch.full(idx.shape,other,dtype=ptr.buf.dtype)
        out[mask]=ptr.buf[idx[mask].long()]
        return out
    @staticmethod
    def store(ptr,val,mask=True):
        idx,val,mask=torch.broadcast_tensors(ptr.offset,torch.as_tensor(val),torch.as_tensor(mask))
        ptr.buf[idx[mask].long()]=val[mask].to(ptr.buf.dtype)
kns={"__name__":__name__,"tl":TL,"triton":S(next_power_of_2=lambda n:1<<(n-1).bit_length())}
kernel_nodes=nodes("v1/attention/ops/metadata.py",{"_token_request","_indexer_decode_metadata_kernel"})
for n in kernel_nodes:n.decorator_list=[]
execute(kernel_nodes,"v1/attention/ops/metadata.py",kns)
class Kernel:
    def __getitem__(self,grid):
        def run(*args,**kwargs):
            kwargs.pop("num_warps",None)
            args=[Ptr(x) if isinstance(x,torch.Tensor) else x for x in args]
            for pid in range(grid[0]):
                TL.pid=pid;kns["_indexer_decode_metadata_kernel"](*args,**kwargs)
        return run
metadata=ModuleType("vllm.v1.attention.ops.metadata")
metadata._indexer_decode_metadata_kernel=Kernel()
sys.modules[metadata.__name__]=metadata
bns={"__name__":__name__,"torch":torch,"triton":S(cdiv=lambda a,b:(a+b-1)//b),
 "current_platform":S(is_cuda=lambda:True),"has_deep_gemm":lambda:True,
 "_supports_native_decode":lambda n:False,
 "DeepSeekV32IndexerDecodeMetadata":lambda **kw:S(**kw),
 "DeepseekV32IndexerMetadata":lambda **kw:S(**kw),
 "get_paged_mqa_logits_metadata":lambda *a,**kw:torch.zeros((1,4),dtype=torch.int32)}
execute(nodes("v1/attention/backends/utils.py",{"split_decodes_and_prefills"}),"v1/attention/backends/utils.py",bns)
build_node=nodes(overlay.INDEXER,{"build"},"DeepseekV32IndexerMetadataBuilder")[0]
execute([build_node],overlay.INDEXER,bns)
build=overlay.compile_build(core,(V/overlay.INDEXER).read_text(),bns["build"],str(HERE/"overlay.py")+":build-cpu")
builder=S(vllm_config=cfg,compress_ratio=1,use_pcp=False,use_flattening=True,
 supports_varlen=True,use_adaptive_verification=False,num_speculative_tokens=4,decode_threshold=5,
 decode_seq_lens_buffer=torch.zeros(256,dtype=torch.int32),
 expanded_block_table_buffer=torch.zeros((256,4),dtype=torch.int32),
 decode_lens_buffer=torch.zeros(256,dtype=torch.int32),
 decode_indices_buffer=torch.zeros(256,dtype=torch.int32),
 per_req_decode_lens_buffer=torch.zeros(32,dtype=torch.int32),
 scheduler_metadata_buffer=torch.zeros((1,4),dtype=torch.int32),
 kv_cache_spec=S(num_states=256),num_sms=1)
metadata_cases=0
for n in range(1,33):
    distributions=[[1]*n,[5]*n,[1+(i%5) for i in range(n)]]
    for lengths in distributions:
        total=sum(lengths);desc=candidate.dispatch(n,total,None,0,max(lengths))
        padded_n=desc.num_reqs;qs=torch.zeros(padded_n+1,dtype=torch.int32)
        qs[1:n+1]=torch.tensor(lengths).cumsum(0);qs[n+1:]=total
        seq=torch.zeros(padded_n,dtype=torch.int32)
        seq[:n]=torch.arange(n)*8+131000
        blocks=torch.arange(padded_n*4,dtype=torch.int32).view(padded_n,4)
        common=S(num_reqs=padded_n,num_actual_tokens=desc.num_tokens,
          query_start_loc=qs,query_start_loc_cpu=qs.clone(),seq_lens=seq,
          slot_mapping=torch.arange(desc.num_tokens),block_table_tensor=blocks,
          dcp_local_seq_lens=None,max_query_len=5,max_seq_len=132099)
        result=build(builder,0,common)
        d=result.decode
        assert not d.decode_is_uniform and d.write_max_decode_len==5
        expected_seq=[];expected_owner=[]
        for owner,q in enumerate(lengths):
            expected_seq.extend(range(int(seq[owner])-q+1,int(seq[owner])+1))
            expected_owner.extend([owner]*q)
        expected_seq += [0]*(desc.num_tokens-total)
        expected_owner += list(range(padded_n,padded_n+desc.num_tokens-total))
        assert d.seq_lens.flatten().tolist()==expected_seq
        assert d.indices.tolist()==expected_owner
        assert d.per_req_decode_lens.tolist()==lengths+[0]*(padded_n-n)
        assert builder.decode_seq_lens_buffer[desc.num_tokens:].eq(0).all()
        assert d.seq_lens.data_ptr()==builder.decode_seq_lens_buffer.data_ptr()
        for i,owner in enumerate(expected_owner[:total]):assert torch.equal(d.block_table[i],blocks[owner])
        metadata_cases+=1
# Isolate the actual changed zero-query decode branch (mixed DBO can have padded
# decode requests with no query tokens before a nonempty prefill microbatch).
patched_tree=core.patched_build_ast((V/overlay.INDEXER).read_text().replace(overlay.BOUND_OLD,overlay.BOUND_NEW,1))
decode_branch=next(n for n in ast.walk(patched_tree) if isinstance(n,ast.If) and ast.unparse(n.test)=="num_decodes > 0")
zero_ns=dict(bns,self=builder,num_decodes=2,num_decode_tokens=0,
 common_attn_metadata=S(query_start_loc=torch.zeros(3,dtype=torch.int32),
 query_start_loc_cpu=torch.zeros(3,dtype=torch.int32),seq_lens=torch.zeros(2,dtype=torch.int32),
 block_table_tensor=torch.zeros((2,4),dtype=torch.int32)),dcp_local_seq_lens=None)
execute([decode_branch],overlay.INDEXER,zero_ns)
zero=zero_ns["decode_metadata"]
assert zero.seq_lens.shape==(1,1) and zero.seq_lens.item()==0
assert zero.indices.tolist()==[2] and zero.decode_lens.tolist()==[1]
assert zero.write_max_decode_len==5 and not zero.decode_is_uniform

# Runner transformation changes only the graph-bound field, preserving QSL,
# logits indexing, native rejection sampling and the scheduler's exact lengths.
runner_source=(V/overlay.RUNNER).read_text()
assert runner_source.count(overlay.INPUT_OLD)==1
runner_node=nodes(overlay.RUNNER,{"prepare_inputs"},"GPUModelRunner")[0]
rns={"__name__":__name__}
execute([runner_node],overlay.RUNNER,rns)
patched_inputs=overlay.compile_inputs(runner_source,rns["prepare_inputs"],str(HERE/"overlay.py")+":inputs-cpu")
assert patched_inputs.__code__.co_argcount==rns["prepare_inputs"].__code__.co_argcount
assert not torch.cuda.is_initialized()
result={"CPU_only":True,"source_pins_verified":True,"dispatch_cases":dispatch_cases,
 "old_uniform_catalogue_misses":native_misses,"native_DP_rank_cases":dp_count,
 "actual_indexer_build_and_kernel_body_cases":metadata_cases,
 "zero_query_persistent_dummy_checked":True,"capture_query1_replay_query5_bound_checked":True,
 "target_token_buckets":sorted(d.num_tokens for d in catalogue),
 "DSpark_fixed_K4_graph_path_preserved":True,"native_adaptive":False,
 "native_DBO_threshold_profiles_accepted":[[256,256],[128,256]],
 "cuda_initialized":False,
 "GPU_correctness_and_formal_benchmark_required":True}
(HERE/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

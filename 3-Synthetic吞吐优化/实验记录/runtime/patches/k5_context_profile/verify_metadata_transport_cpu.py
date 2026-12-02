"""Execute pinned q6 indexer metadata bodies and real packet fallback on CPU."""
from pathlib import Path
from types import SimpleNamespace as S,ModuleType
from collections import Counter
from contextlib import nullcontext
import ast,copy,json,sys,hashlib
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from k5_context_profile import profile
profile.install_profile_bindings()
from balanced_k4_20261115 import overlay
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
# Reuse only the actual CPU metadata/kernel portion of the source-pinned fixture.
fixture=HERE.parent/"balanced_k4_20261115/verify_metadata_cpu.py"
source=fixture.read_text()
section=source[source.index("# Execute actual Triton"):source.index("# Runner transformation")]
changes=[("num_speculative_tokens=4","num_speculative_tokens=5",1),
 ("decode_threshold=5","decode_threshold=6",1),("[5]*n","[6]*n",1),("i%5","i%6",1),
 ("max_query_len=5","max_query_len=6",1),("max_seq_len=132099","max_seq_len=327680",1),
 ("write_max_decode_len==5","write_max_decode_len==6",2)]
for old,new,count in changes:
 assert section.count(old)==count,(old,section.count(old))
 section=section.replace(old,new)
# A basic descriptor with same native q6 token grid; real dispatch is tested separately.
tree=ast.parse((V/"config/compilation.py").read_text())
grid_node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="varlen_decode_cudagraph_capture_grid")
scope={}
exec(compile(ast.Module(body=[grid_node],type_ignores=[]),"<native-grid>","exec"),scope)
grid=scope[grid_node.name](192,False)
def desc(n,total,*args):
 cap=next(t for t in grid if t>=total)
 return S(num_tokens=cap,num_reqs=min(cap,32))
candidate=S(dispatch=desc)
cfg=S(speculative_config=S(enable_adaptive_verification=False),parallel_config=S(tensor_parallel_size=1),
 model_config=S(max_model_len=327680))
def nodes(rel,names,cls=None):
 t=ast.parse((V/rel).read_text())
 body=next(n for n in t.body if isinstance(n,ast.ClassDef) and n.name==cls).body if cls else t.body
 return [copy.deepcopy(n) for n in body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
def execute(items,rel,namespace):
 code=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*items],type_ignores=[])
 exec(compile(ast.fix_missing_locations(code),str(V/rel),"exec"),namespace)
core=overlay.load_core()
ns=dict(__name__=__name__,torch=torch,S=S,ModuleType=ModuleType,sys=sys,ast=ast,
 HERE=HERE,V=V,nodes=nodes,execute=execute,overlay=overlay,core=core,candidate=candidate,cfg=cfg)
exec(compile(section,str(HERE/"q6_indexer_fixture.py"),"exec"),ns)
assert ns["metadata_cases"]==96 and ns["zero"].write_max_decode_len==6
# Native support predicate is flattened on SM120 even at q6.
indexer_tree=ast.parse((V/overlay.INDEXER).read_text())
fn=next(n for n in indexer_tree.body if isinstance(n,ast.FunctionDef) and n.name=="_supports_native_decode")
ips=dict(current_platform=S(is_cuda=lambda:True,is_device_capability_family=lambda f:f==120),
 has_deep_gemm=lambda:True,native_next_n_supported=lambda n:False)
exec(compile(ast.Module(body=[fn],type_ignores=[]),"<native-indexer-support>","exec"),ips)
assert not ips[fn.name](6) and ips[fn.name](1)

# Actual nested FP8 and packet prepare/apply functions with inert CPU comm surfaces.
ROOT=HERE.parents[2]
def nested(rel,name):
 t=ast.parse((HERE.parent/rel).read_text())
 return copy.deepcopy(next(n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name==name))
def extract_nested_class(rel,name,base):
 t=ast.parse((HERE.parent/rel).read_text())
 cls=copy.deepcopy(next(n for n in ast.walk(t) if isinstance(n,ast.ClassDef) and n.name==name))
 cls.bases=[ast.Name(id=base,ctx=ast.Load())]
 cls.decorator_list=[]
 cls.body=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="apply"]
 return cls
def run(nodes,namespace):
 exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),*nodes],type_ignores=[])),"<actual-packet-cpu>","exec"),namespace)
from packed_fp8_transport_research.fused import worker_bootstrap as packet
from mixed_packet_20261114.policy import mixed_counts
from balanced_k4_packet_20261115.policy import ALLOWED_ROWS,use_decode_consumer
metadata=[S(get_chunk_sizes_across_dp_rank=lambda:[192]*4)]
capture=[True];calls=[]
fake_torch=S(uint8=torch.uint8,bfloat16=torch.bfloat16,cuda=S(is_current_stream_capturing=lambda:capture[0]))
group=S(dispatch=lambda q,w,i,**kw:(torch.cat([q]*4),torch.cat([w]*4),torch.cat([i]*4),[torch.cat([x]*4) for x in kw["extra_tensors"]]))
naive=S(get_ep_group=lambda:group)
def quantize(a):
 calls.append("separate_fp8_quantize")
 return torch.zeros_like(a,dtype=torch.uint8),torch.zeros((a.shape[0],a.shape[1]//32),dtype=torch.uint8)
def native_prepare(*a,**k):raise AssertionError("Unexpected BF16 fallback")
def forbidden_packet(*a,**k):raise AssertionError("Unknown row selected packet during capture")
mapping=S(numel=lambda:256,data_ptr=lambda:7)
entry_ns=dict(torch=torch,original=native_prepare,quantize=quantize,naive=naive,
 get_forward_context=lambda:S(dp_metadata=metadata[0]),dispatch_uses_fp8=lambda m,n:True)
run([nested("agrs_fp8_research/entry.py","prepare")],entry_ns)
fp8_prepare=entry_ns["prepare"]
want_ns=dict(native_want=packet.want_packet,torch=fake_torch,mixed_counts=mixed_counts,
 _OWNERS={},COUNTERS=Counter())
run([nested("balanced_k4_packet_20261115/mixed_overlay.py","want")],want_ns)
selected=frozenset(ALLOWED_ROWS)
packet_surface=S(want_packet=want_ns["want"])
packet_prepare=packet.make_prepare(fp8_prepare,None,S(quantize_packet=forbidden_packet),None,
 lambda m,n:True,lambda:S(dp_metadata=metadata[0]),selected,get_sync_group=lambda x:group)
# make_prepare resolves its own module global want_packet at call time.
old_want=packet.want_packet;packet.want_packet=want_ns["want"]
try:
 owner=S(_lora_context=None,is_sequence_parallel=False,_comm_region=lambda:nullcontext())
 a=torch.zeros((192,4096),dtype=torch.bfloat16)
 weights=torch.ones((192,6),dtype=torch.float32)
 ids=torch.zeros((192,6),dtype=torch.int32)
 q,s,_,returned_ids,returned_weights=packet_prepare(owner,a,weights,ids,256,mapping,False,None,True)
 assert q.is_contiguous() and q.dtype==torch.uint8 and q.shape==(768,4096)
 assert torch.equal(returned_ids,torch.cat([ids]*4)) and torch.equal(returned_weights,torch.cat([weights]*4)) and calls==["separate_fp8_quantize"]
 assert not want_ns["want"](metadata[0],mapping,lambda m,n:True,selected)
 metadata[0]=S(get_chunk_sizes_across_dp_rank=lambda:[160]*4)
 assert want_ns["want"](metadata[0],mapping,lambda m,n:True,selected)
 metadata[0]=S(get_chunk_sizes_across_dp_rank=lambda:[192]*4)
finally:packet.want_packet=old_want
partial_calls=[]
def finish(**kw):
 assert kw["payload"] is q and kw["payload"].is_contiguous()
 partial_calls.append(kw["plan"])
 return "contiguous_prequant_consumer"
base=type("NativeBase",(),{"apply":lambda *a:"BF16native"})
consumer_ns=dict(torch=torch,NativeBase=base,run_prequant=finish,
 _vllm_b12x=S(_workspace_as_b12x_scratch=lambda w,p:w,_normalize_topk_weights=lambda w:w,_normalize_topk_ids=lambda i:i))
run([extract_nested_class("agrs_fp8_research/entry.py","PrequantExperts","NativeBase")],consumer_ns)
consumer_ns.update(original_experts=consumer_ns["PrequantExperts"],rows=selected)
run([extract_nested_class("packed_fp8_transport_research/fused/worker_bootstrap.py","PacketExperts","original_experts")],consumer_ns)
consumer_ns.update(base=consumer_ns["PacketExperts"],use_decode_consumer=use_decode_consumer,decode_rows=selected)
run([extract_nested_class("balanced_k4_packet_20261115/mixed_overlay.py","MixedPacketExperts","base")],consumer_ns)
expert=consumer_ns["MixedPacketExperts"]()
expert._task3_map_ptr=expert._task3_global_e=7
expert._task3_global_e=256
plan=S(launch_plan=S(implementation="dynamic"))
expert._plan=lambda **kw:plan
expert._prepared=lambda:object()
out=torch.zeros((768,4096),dtype=torch.bfloat16)
result=expert.apply(out,q,None,None,returned_weights,returned_ids,"silu",256,mapping,s,None,None,object(),None,False)
assert result=="contiguous_prequant_consumer" and partial_calls==[plan]
assert not torch.cuda.is_initialized()
evidence=dict(passed=True,CPU_only=True,real_q6_indexer_kernel_cases=ns["metadata_cases"],
 persistent_zero_query_q6_checked=True,real_SM120_native_next6_flattened=True,
 actual_capture768_prepare_separateFP8=True,local192_gathered_global768=True,actual_contiguous768_consumer_chain=True,
 actual_capture640_packet_selected=True,unknown_capture_guard_unchanged=True,
 GPU_qualified=False,cuda_initialized=False,
 source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"metadata-transport-cpu-evidence-v2.json").open("x") as f:json.dump(evidence,f,indent=2)
print(json.dumps(evidence,indent=2))

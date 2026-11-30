"""Execute real packet-selection and installed consumer dispatch on inert CUDA surfaces."""
import sys,os,json,types,hashlib
from pathlib import Path
from types import SimpleNamespace as NS
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from balanced_k4_packet_20261115.policy import ALLOWED_ROWS,selected_rows
from packed_fp8_transport_research.fused import worker_bootstrap as packet
import balanced_k4_packet_20261115.mixed_overlay as mixed
count=0
for n in range(1,701):
    try:
        got=selected_rows(str(n))
        assert n in ALLOWED_ROWS and got=={n}
    except ValueError:
        assert n not in ALLOWED_ROWS
    count+=1
os.environ["TASK3_PACKED_FP8_FUSED_ROWS"]=",".join(map(str,sorted(ALLOWED_ROWS)))
capture=[True]
class Base:
    _task3_packet_fp8_fused=True
    def apply(self,*args):return "native_packet_consumer"
adapter=types.ModuleType("b12x_ep_adapter_v2");adapter._vllm_b12x=NS(B12xExperts=Base)
torch=types.ModuleType("torch");torch.uint8="uint8";torch.bfloat16="bf16"
torch.cuda=NS(is_current_stream_capturing=lambda:capture[0])
torch.inference_mode=lambda:(lambda fn:fn)
moe=types.ModuleType("b12x.moe");moe.fused_moe=NS()
sys.modules.update({"torch":torch,"b12x_ep_adapter_v2":adapter,"b12x.moe":moe,
 "packed_fp8_transport_research.fused.packet_impl":types.ModuleType("packet_impl"),
 "packed_fp8_transport_research.fused.source_quant_packet":types.ModuleType("source_quant_packet")})
from balanced_k4_packet_20261115.binding import install
binding=install()
assert packet.selected_rows is selected_rows
packet._STATE={"transport_mode":"reviewed_async","global_rows":sorted(ALLOWED_ROWS)}
os.environ["TASK3_MIXED_PACKET"]="1"
result=mixed.install(NS(parallel_config=NS(data_parallel_size=4,tensor_parallel_size=1,pipeline_parallel_size=1,enable_expert_parallel=True)))
owner=adapter._vllm_b12x.B12xExperts();owner._task3_map_ptr=7
for n in sorted(ALLOWED_ROWS):
    hs=NS(shape=(n,4096),dtype="uint8",is_contiguous=lambda:False)
    for capturing in (True,False):
        capture[0]=capturing
        out=owner.apply(None,hs,None,None,None,None,None,256,NS(data_ptr=lambda:7),None,None,None,None,None,False)
        assert out=="native_packet_consumer"
        count+=1
for n in (513,641,650,8576):
    capture[0]=True
    try:
        hs=NS(shape=(n,4096),dtype="uint8",is_contiguous=lambda:False)
        owner.apply(None,hs,None,None,None,None,None,256,NS(data_ptr=lambda:7),None,None,None,None,None,False)
        raise AssertionError("Unknown mixed capture admitted")
    except RuntimeError as e:assert "eager-only" in str(e)
    count+=1
for n in sorted(ALLOWED_ROWS):
    capture[0]=True
    meta=NS(get_chunk_sizes_across_dp_rank=lambda n=n:[n//4]*3+[n-3*(n//4)])
    assert packet.want_packet(meta,None,lambda m,t:True,ALLOWED_ROWS)
    assert not packet.want_packet(meta,None,lambda m,t:False,ALLOWED_ROWS)
    count+=2
capture[0]=True
assert not packet.want_packet(NS(get_chunk_sizes_across_dp_rank=lambda:[160,160,160,170]),None,lambda m,t:True,ALLOWED_ROWS)
capture[0]=False
assert packet.want_packet(NS(get_chunk_sizes_across_dp_rank=lambda:[160,160,160,170]),None,lambda m,t:True,ALLOWED_ROWS)
count+=2
evidence={"passed":True,"cases":count,"actual_installed_class":True,"capture_dispatch_executed":True,"unknown_mixed_capture_rejected":True,"no_GPU_execution":True,"selected_rows":sorted(ALLOWED_ROWS)}
(HERE/"cpu-evidence.json").write_text(json.dumps(evidence,indent=2)+"\n")
print(json.dumps(evidence))

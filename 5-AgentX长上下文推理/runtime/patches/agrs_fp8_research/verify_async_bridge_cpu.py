"""No torch/CUDA imports: execute the real bridge with distinct lane receipts."""
from pathlib import Path
from types import SimpleNamespace
import ast,json,sys
import fp8_async_bridge as bridge

class Tensor:
    def __init__(self,name,rows=32):self.name=name;self.rows=rows;self.device="fake-device"
    def __repr__(self):return self.name
class Receipt:
    def __init__(self,result,inputs):self.result=result;self.keepalive=inputs;self.joined=False;self.waits=0
    def hook(self):
        if not self.joined:self.waits+=1;self.joined=True
    def receive(self):self.hook();return self.result

calls=[];receipts=[];capture=False;global_rows=128

def quant(a):calls.append(("source_quant",a.name));return Tensor(a.name+"/q",a.rows),Tensor(a.name+"/s",a.rows)
def original(self,*args):calls.append(("native_async",args[0].name));return None,lambda:("native",args[0].name)
def sync(self,a,*args):calls.append(("sync_fp8_capture",a.name));return (a.name+"/gq",a.name+"/gs",None,"ids","weights")
class Group:
    def dispatch(self,payload,weights,ids,**kwargs):
        calls.append(("ag",payload.name))
        assert len(kwargs["extra_tensors"])==1
        scale=kwargs["extra_tensors"][0]
        assert payload.name.rsplit("/",1)[0]==scale.name.rsplit("/",1)[0]
        return payload,weights,ids,[scale]
def enqueue(fn,inputs,device):
    receipt=Receipt(fn(),inputs);receipts.append(receipt);return receipt

overlay=SimpleNamespace(_prepare_async=original,_ensure_agrs=lambda self:Group(),_B=SimpleNamespace(torch=SimpleNamespace(cuda=SimpleNamespace(is_current_stream_capturing=lambda:capture))),_enqueue=enqueue,_callbacks=lambda r,receive:(r.hook,receive))
context=lambda:SimpleNamespace(dp_metadata=SimpleNamespace(get_chunk_sizes_across_dp_rank=lambda:[global_rows//4]*4))
prepare=bridge.make_prepare_async(overlay,sync,quant,lambda mapping,rows:rows==128,context)
owner=SimpleNamespace(_lora_context=None,is_sequence_parallel=False)
mapping=SimpleNamespace(numel=lambda:256)

def run(a,defer=True):return prepare(owner,a,"weights","ids",256,mapping,False,None,defer)
a,b=Tensor("lane-A"),Tensor("lane-B")
hook_a,recv_a=run(a);hook_b,recv_b=run(b)
assert calls==[("source_quant","lane-A"),("ag","lane-A/q"),("source_quant","lane-B"),("ag","lane-B/q")]
assert receipts[0] is not receipts[1] and receipts[0].keepalive[1] is not receipts[1].keepalive[1]
# Reverse receiving order must preserve each lane payload and scale ownership.
hook_b();result_b=recv_b();hook_a();result_a=recv_a()
assert result_a[0].name=="lane-A/q" and result_a[1].name=="lane-A/s"
assert result_b[0].name=="lane-B/q" and result_b[1].name=="lane-B/s"
assert all(r.waits==1 for r in receipts)
capture=True;calls.clear();before=len(receipts)
hook,receive=run(a)
assert hook is None and receive()==("lane-A/gq","lane-A/gs",None,"ids","weights")
assert calls==[("sync_fp8_capture","lane-A")] and len(receipts)==before
capture=False;global_rows=4;calls.clear()
assert run(a)[1]()==("native","lane-A") and calls==[("native_async","lane-A")]
global_rows=128;calls.clear()
assert run(a,False)[1]()==("native","lane-A") and calls==[("native_async","lane-A")]
owner._lora_context=object()
try:run(a)
except ValueError:pass
else:raise AssertionError("LoRA unexpectedly accepted")
for p in (Path(bridge.__file__),Path(__file__)):ast.parse(p.read_text())
assert "torch" not in sys.modules
result={"status":"fp8_async_bridge_cpu_contract_passed","cuda_initialized":False,"tests":["source_quant_before_real_dispatch_callback","uint8_payload_scale_extras_contract","separate_lane_keepalives_and_receipts","reverse_lane_receivers_no_cross_contamination","single_completion_wait_per_lane","capture_installed_FP8_sync_no_eager_receipt","micro_unknown_native_async_before_quant","nondeferred_native_async","LoRA_rejected"],"gpu_async_lane_dbo_graph_qualification":"pending"}
Path(__file__).with_name("async-bridge-cpu-contract.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result))

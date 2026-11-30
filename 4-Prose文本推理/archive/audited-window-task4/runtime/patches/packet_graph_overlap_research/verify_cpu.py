"""CPU event-routing contract and actual pinned-nightly composition."""
import os,sys,runpy,json
from pathlib import Path
from types import SimpleNamespace as NS
R=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(R/'runtime/patches'))
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
from packet_graph_overlap_research import integration as candidate
log=[]
x=NS(shape=(32,4096));weights=NS(shape=(32,6));ids=NS(element_size=lambda:4)
expert_map=NS(numel=lambda:256)
fields=('q','scales','weights','ids');packet_token=object();group=object()
from packed_fp8_transport_research.fused.worker_bootstrap import result_tuple
adapter=candidate.PacketGraphOverlap.__new__(candidate.PacketGraphOverlap)
adapter.active=lambda:True
adapter.packet=NS(want_packet=lambda *a:True,result_tuple=result_tuple,
 packet_fields=lambda g,p,n,s,l: (log.append(('one_AG',g is group,p is packet_token,n,s)) or fields))
adapter.producer=NS(quantize_packet=lambda *a: (log.append('one_quantize') or packet_token))
adapter.layout=NS(make=lambda *a:'layout')
adapter.rows=frozenset([128,256,512]);adapter.dispatch_gate=lambda *a:True
adapter.get_forward_context=lambda:NS(dp_metadata='cpu_metadata')
adapter.overlay=NS(_ensure_agrs=lambda obj:group,
 _callbacks=lambda receipt,receive:(receipt.yield_hook,receive))
def enqueue(operation,keepalive):
 log.append('fork');result=operation()
 return NS(yield_hook=lambda:None,receive=lambda:(log.append('own_join') or result))
adapter.enqueue=enqueue
owner=NS(_lora_context=None,is_sequence_parallel=False)
hook,receive=adapter.prepare(owner,x,weights,ids,256,expert_map,False,None,True)
assert callable(hook) and 'own_join' not in log
hook();assert 'own_join' not in log
assert receive()==('q','scales',None,'ids','weights')
assert log==['one_quantize','fork',('one_AG',True,True,32,False),'own_join'],log
adapter.active=lambda:False
adapter.previous_prepare=lambda *a:'unchanged_eager'
assert adapter.prepare(owner,x,weights,ids,256,expert_map,False,None,True)=='unchanged_eager'
# Whole decode uses one independent graph stream and joins only at receive.
from contextlib import contextmanager
trace=[]
class Stream:
 def __init__(self,name):self.name=name
 def wait_event(self,event):trace.append((self.name,'wait',event.name))
class Event:
 count=0
 def __init__(self):self.name='event'+str(Event.count);Event.count+=1
 def record(self,stream):trace.append((self.name,'record',stream.name))
@contextmanager
def stream_context(stream):
 trace.append(('enter',stream.name));yield;trace.append(('exit',stream.name))
main,comm=Stream('compute'),Stream('communication')
transport=candidate.PacketGraphOverlap.__new__(candidate.PacketGraphOverlap)
transport.whole_decode=True;transport.serial_graph_stream=comm
fake_cuda=NS(is_current_stream_capturing=lambda:True,Event=Event,stream=stream_context)
transport.overlay=NS(_B=NS(torch=NS(cuda=fake_cuda),ub=NS(dbo_enabled=lambda:False),current_stream=lambda:main),_record_tree=lambda *a:None)
receipt=transport.enqueue(lambda:(trace.append('RS') or 'result'),('input',))
assert transport.active()
trace.append('shared_expert')
assert receipt.receive()=='result';receipt.receive()
assert trace==[('event0','record','compute'),('enter','communication'),('communication','wait','event0'),'RS',('event1','record','communication'),('exit','communication'),'shared_expert',('compute','wait','event1')],trace
transport.whole_decode=False
assert not transport.active()

# Exercise the real installer chain, including actual source identity checks.
sys.argv=['verify_real_worker_import_cpu.py','async']
runpy.run_path(str(R/'runtime/patches/packed_fp8_transport_research/fused/verify_real_worker_import_cpu.py'),run_name='__main__')
from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from b12x_ep_adapter_v2 import _vllm_b12x
cls=naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular
before=(cls.prepare,cls._allocate_combine_input,_vllm_b12x.B12xExperts)
os.environ['TASK3_PACKET_GRAPH_OVERLAP']='1'
os.environ['TASK3_PACKET_GRAPH_WHOLE_DECODE']='1'
config=NS(parallel_config=NS(enable_dbo=True,enable_expert_parallel=True,data_parallel_size=4,tensor_parallel_size=1,pipeline_parallel_size=1))
state=candidate.install(config)
assert state['installed'] and state['whole_decode_graph_overlap']
assert before==(cls.prepare,cls._allocate_combine_input,_vllm_b12x.B12xExperts)
assert cls.prepare_async._task3_packet_graph_overlap and cls.finalize_async._task3_packet_graph_overlap
assert candidate._STATE.previous_prepare.__module__=='packed_fp8_transport_research.fused.worker_bootstrap'
assert candidate._STATE.overlay is sys.modules['task3_agrs_async_nightly']
import torch
assert not torch.cuda.is_initialized()
result={'CPU_contract':'passed','actual_nightly_import_and_composition':True,'one_packet_AG':True,'handoff_nonblocking_own_receiver_joins':True,'eager_packet_path_retained':True,'packet_consumer_and_lane_storage_retained':True,'whole_decode_graph_fork_and_join':True,'cuda_initialized':False,'gpu_qualified':False}
Path(__file__).with_name('cpu-evidence.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)

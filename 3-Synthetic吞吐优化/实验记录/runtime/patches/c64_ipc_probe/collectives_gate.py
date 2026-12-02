from pathlib import Path
import os,json,statistics,hashlib
from datetime import timedelta
R=Path(__file__).resolve().parents[3];O=R/'results/ipc-collectives-gate-001'
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3' and os.environ.get('WORLD_SIZE')=='4'
assert json.loads((R/'results/ipc-peer-gate-001/summary.json').read_text())['passed']
import torch,torch.distributed as dist
from unittest.mock import patch
torch.set_num_threads(2);torch.set_num_interop_threads(1);rank=int(os.environ['RANK']);torch.cuda.set_device(rank);dev=torch.device('cuda',rank)
dist.init_process_group('gloo',timeout=timedelta(seconds=120))
import vllm.distributed.device_communicators.custom_all_reduce as ca
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.platforms import current_platform
comm=PyNcclCommunicator(dist.group.WORLD,device=dev)
# Override only PCIe topology eligibility inside this standalone constructor.
# Every physical peer path passed actual IPC write/read gate, no driver-only trust.
with patch.object(current_platform,'is_fully_connected',return_value=True),patch.object(ca,'_can_p2p',return_value=True):
 ipc=ca.CustomAllreduce(dist.group.WORLD,dev,max_size=8*1024**2,max_all_gather_size=2*1024**2,max_reduce_scatter_size=16*1024**2,register_graph_buffers=False)
assert not ipc.disabled and ipc.fully_connected
records=[];stream=torch.cuda.Stream()
def timing(fn):
 dist.barrier();torch.cuda.synchronize()
 with torch.cuda.stream(stream):
  for _ in range(5):fn()
  a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
  for _ in range(30):fn()
  b.record()
 b.synchronize();v=a.elapsed_time(b)/30*1000;vs=[None]*4;dist.all_gather_object(vs,v);return max(vs)
for count in [40,80,160]:
 for kind in ['AG','RS']:
  for lane in [0,1]:
   h=4304 if kind=='AG' else 4096;dtype=torch.uint8 if kind=='AG' else torch.bfloat16
   x=torch.empty((count if kind=='AG' else 4*count,h),device=dev,dtype=dtype);base=torch.empty((4*count if kind=='AG' else count,h),device=dev,dtype=dtype)
   outputs={};graphs={}
   def candidate():
    if kind=='AG':return ipc.custom_all_gather(x.view(torch.float32)).view(torch.uint8)
    return ipc.custom_reduce_scatter(x)
   def original():
    if kind=='AG':comm.all_gather(base,x,stream=stream)
    else:comm.reduce_scatter(base,x,stream=stream)
    return base
   x.zero_();torch.cuda.synchronize()
   with torch.cuda.stream(stream):
    for _ in range(3):candidate();original()
   stream.synchronize()
   for name,fn in [('ipc',candidate),('nccl',original)]:
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):outputs[name]=fn()
    graphs[name]=g
   checks=[]
   for generation in range(3):
    def vals(who,rows):
     a=torch.arange(rows*h,dtype=torch.int64).view(rows,h)
     return ((a*13+who*31+generation*17+lane*7)%256).to(torch.uint8) if kind=='AG' else (((a*13+who*7+generation*17+lane*3)%63-31).float()/32).to(torch.bfloat16)
    x.copy_(vals(rank,x.shape[0]));before=x.clone()
    oracle=(torch.cat([vals(w,count) for w in range(4)]) if kind=='AG' else sum(vals(w,4*count)[rank*count:(rank+1)*count].float() for w in range(4)).to(dtype)).to(dev)
    torch.cuda.synchronize();dist.barrier()
    for mode in ['eager','graph']:
     with torch.cuda.stream(stream):
      if mode=='eager':actual=candidate();ref=original()
      else:graphs['ipc'].replay();graphs['nccl'].replay();actual=outputs['ipc'];ref=outputs['nccl']
     stream.synchronize();exact=torch.equal(actual,oracle);rel=0. if kind=='AG' and exact else float((actual.float()-oracle.float()).norm()/oracle.float().norm().clamp_min(1e-12))
     check={'generation':generation,'mode':mode,'byte_exact':exact,'relL2':rel,'input_immutable':torch.equal(x,before),'vs_nccl_exact':torch.equal(actual,ref),'passed':exact if kind=='AG' else rel<.01};checks.append(check)
   flags=[None]*4;dist.all_gather_object(flags,all(c['passed'] and c['input_immutable'] for c in checks));assert all(flags),'IPC correctness failed'
   times={name:[timing(graphs[name].replay) for _ in range(4)] for name in graphs}
   row={'rank':rank,'rows_per_rank':count,'kind':kind,'lane':lane,'checks':checks,'graph_us':times,'speedup':statistics.median(times['nccl'])/statistics.median(times['ipc']),'passed':True}
   records.append(row)
   with (O/f'rank{rank}.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
   if rank==0:print(json.dumps({k:row[k] for k in ['rows_per_rank','kind','lane','graph_us','speedup','passed']}),flush=True)
   del graphs,outputs,x,base,before,oracle,actual,ref;torch.cuda.synchronize();dist.barrier()
allrows=[None]*4;dist.all_gather_object(allrows,records)
if rank==0:(O/'summary.json').write_text(json.dumps({'passed':True,'standalone_only':True,'physical_GPUs':[0,1,2,3],'topology_eligibility_override':True,'peer_checks':'ipc-peer-gate-001','records_by_rank':allrows},indent=2))
ipc.close();dist.barrier();dist.destroy_process_group()

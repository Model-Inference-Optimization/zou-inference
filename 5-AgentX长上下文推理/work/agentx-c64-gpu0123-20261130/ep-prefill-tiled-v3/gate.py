"""Root-only fresh native-prefill+tiled-callback composition gate; default inert."""
import argparse,ast,hashlib,importlib.util,json,os,statistics,time,traceback
from pathlib import Path
from prefilltiled.contracts import W,RESULTS,BASE,PACKAGE,PRIMITIVE,TILED,KERNEL_SHA,sha,require,load,package,PRIMITIVE_SHA,verify
from prefilltiled import runtime
WIDTHS=(513,1025,4097,32769,65535,65536)
MODES=('random','ties','zero','neginf','posinf')

def native_wrapper_source(raw,decode_old,decode_new):
 tree=runtime.install_ast(raw,decode_old,decode_new,True);install=next(n for n in tree.body if isinstance(n,ast.FunctionDef));node=next(n for n in ast.walk(install)if isinstance(n,ast.FunctionDef)and n.name=='prefill');node.decorator_list=[]
 return ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
def run(out):
 require(os.environ.get('CUDA_VISIBLE_DEVICES')=='0','Explicit physicalGPU0 only')
 require(out.parent==RESULTS and out.name.startswith('prefill-tiled-composition-')and not out.exists(),'Fresh own composition results only')
 import subprocess
 require(not subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU0 busy; never stop anything')
 out.mkdir();report=dict(passed=False,complete=False,formal_eligible=False,service_modified=False,physical_gpus=[0],cases=[],timings=[],kernel_sha256=KERNEL_SHA,runtime_sha256=sha(PACKAGE/'prefilltiled/runtime.py'),started=time.time())
 def save():(out/'summary.json').write_text(json.dumps(report,indent=2))
 save()
 try:
  verify();package(PRIMITIVE,PRIMITIVE_SHA);require(sha(PRIMITIVE/'kernel.py')==KERNEL_SHA,'Exact GPU-passed tiledV2')
  load('_composition_tiled_contracts',TILED/'tileddecode/contracts.py').receipt(RESULTS/'stable-selector-tiled-v2-20261130T1440/summary.json')
  import torch
  from vllm.platforms import current_platform
  current_platform.import_kernels();torch.cuda.set_device(0)
  from vllm.triton_utils import triton
  require(current_platform.is_device_capability_family(120),'SM120 only')
  import sys
  require(callable(torch.ops._C.top_k_per_row_prefill),'Actual registered native prefill selector op')
  libraries=[module.__file__ for name,module in tuple(sys.modules.items())if name.startswith('vllm._C')and getattr(module,'__file__',None)]
  require(bool(libraries),'Actual already-loaded vLLM native extension libraries')
  report['native_libraries']=[dict(path=str(path),sha256=sha(path))for path in sorted(set(libraries))]
  kernel=load('_composition_exact_tiled_v2',PRIMITIVE/'kernel.py');parentpath=W/'stable-cutoff-primitive-v2/kernel.py';require(sha(parentpath)=='1781bf3c56e4f989e348fe814fb1b0747a342251da5f63ed4403fe4cbcd0d7bf','Exact original fullrow repair')
  parent=load('_composition_parent_repair',parentpath)
  decode_constants={n.targets[0].id:ast.literal_eval(n.value)for n in ast.parse((TILED/'tileddecode/runtime.py').read_text()).body if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)and n.targets[0].id in('OLD','NEW')}
  # The runtime callback only indexes buffers/streams and launches already passed
  # kernels. Gate calls the exact actual parent prefill AST, not a copied formula.
  raw=(BASE/'nativedbo/selectors.py').read_text();failures=[];native_count=[0]
  def native(*args):native_count[0]+=1;return torch.ops._C.top_k_per_row_prefill(*args)
  state=runtime.allocate_state(torch,'cuda',max_rows=32)
  aggregate=load('_composition_original_aggregate',BASE/'nativedbo/status_kernel.py').aggregate
  callback=runtime.make_repair(state,kernel,torch,triton,aggregate)
  ns=dict(require=require,native_prefill=native,_tiled_prefill_repair=callback,failures=failures)
  exec(compile(native_wrapper_source(raw,decode_constants['OLD'],decode_constants['NEW']),'actual-native-prefill-composition','exec'),ns);prefill=ns['prefill']
  def call(logits,starts,ends,output):
   before=native_count[0];value=prefill(logits,starts,ends,output,logits.shape[0],logits.stride(0),logits.stride(1),512);require(native_count[0]==before+1,'Native prefill exactly once');return value
  def guards():return all(bool((x[:runtime.GUARD]==-17171).all().item()and(x[-runtime.GUARD:]==-17171).all().item())for x in state['allocations'])
  def oracle(logits,starts,ends,output):
   for row,(lo,hi)in enumerate(zip(starts.cpu().tolist(),ends.cpu().tolist())):
    ids=torch.argsort(logits[row,lo:hi],descending=True,stable=True)[:512].sort().values.to(torch.int32)
    want=torch.cat([ids,torch.full((512-len(ids),),-1,device='cuda',dtype=torch.int32)]);require(torch.equal(want,output[row]),'Stable score/membership oracle')
  def compare(logits,starts,ends,output):
   ref=output.clone();rs=torch.empty((len(starts),4),device='cuda',dtype=torch.int32)
   parent._repair[(len(starts),)](logits,starts,ends,ref,rs,logits.shape[1],logits.stride(0),1,triton.next_power_of_2(logits.shape[1]),num_warps=8)
   call(logits,starts,ends,output);torch.cuda.synchronize()
   slot=state['slots'][state['streams'][int(torch.cuda.current_stream().cuda_stream)]]
   require(torch.equal(output,ref)and torch.equal(slot['status'][:len(starts)],rs),'Exact original fullrow output/status')
   oracle(logits,starts,ends,output);require(guards(),'All8workspace guards');return slot
  for width in WIDTHS:
   for mode in MODES:
    report['current']=dict(kind='normal',width=width,mode=mode);save()
    n=8;gen=torch.Generator(device='cuda').manual_seed(width+731);logits=torch.randn((n,width),generator=gen,device='cuda')
    if mode=='ties':logits.fill_(1.);logits[:,17:517]=2.
    if mode=='zero':logits.zero_()
    if mode=='neginf':logits.fill_(-float('inf'))
    if mode=='posinf':logits.fill_(float('inf'))
    starts=torch.tensor([0,0,0,0,0,1,7,17],device='cuda',dtype=torch.int32)
    ends=torch.tensor([0,1,511,512,513,min(width,1025),width,width],device='cuda',dtype=torch.int32)
    obase=torch.full((n+2,512),-17171,device='cuda',dtype=torch.int32);output=obase[1:-1];original=logits.clone()
    torch.save(dict(logits=logits.cpu(),starts=starts.cpu(),ends=ends.cpu()),out/f'{width}-{mode}-input.pt')
    for repeat in range(3):
     for slot in state['slots']:
      for v in slot.values():v.fill_(13+repeat)
     torch.ops._C.top_k_per_row_prefill(logits,starts,ends,output,n,logits.stride(0),1,512)
     compare(logits,starts,ends,output)
     require(torch.equal(logits,original)and bool((obase[[0,-1]]==-17171).all().item()),'Original logits/output guards')
    torch.save(dict(output=output.cpu(),status=state['slots'][0]['status'][:n].cpu()),out/f'{width}-{mode}-output.pt')
    report['cases'].append(dict(kind='normal',width=width,mode=mode,passed=True,native_once=True,exact_parent=True,exact_oracle=True,guards=True,poison=True,repeats=3));save()
  # Reuse the exact callback directly on malformed short native padding to
  # preserve the V2 fix. These controls do not claim a second native selection.
  for extent,start in [(0,0),(1,0),(1,17),(511,7)]:
   logits=torch.zeros((1,1025),device='cuda');starts=torch.tensor([start],device='cuda',dtype=torch.int32);ends=torch.tensor([start+extent],device='cuda',dtype=torch.int32);output=torch.full((1,512),-1,device='cuda',dtype=torch.int32)
   if extent:output[0,:extent]=torch.arange(extent,device='cuda',dtype=torch.int32)
   output[0,extent]=777;ref=output.clone();rs=torch.empty((1,4),device='cuda',dtype=torch.int32)
   parent._repair[(1,)](logits,starts,ends,ref,rs,1025,1025,1,2048,num_warps=8);callback(logits,starts,ends,output);torch.cuda.synchronize();require(torch.equal(ref,output)and torch.equal(rs,state['slots'][0]['status'][:1])and guards(),'Short stale positive padding')
   report['cases'].append(dict(kind='stale_short',extent=extent,start=start,passed=True));save()
  holders=[]
  for lane,width in enumerate((4097,65535)):
   n=16;logits=torch.zeros((n,width),device='cuda');starts=torch.full((n,),17,device='cuda',dtype=torch.int32);ends=torch.full((n,),width,device='cuda',dtype=torch.int32);output=torch.empty((n,512),device='cuda',dtype=torch.int32);stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
   with torch.cuda.stream(stream):call(logits,starts,ends,output)
   stream.synchronize();graph=torch.cuda.CUDAGraph()
   with torch.cuda.graph(graph,stream=stream):call(logits,starts,ends,output)
   holders.append((stream,graph,logits,starts,ends,output,width))
  indices=[state['streams'][int(h[0].cuda_stream)]for h in holders];require(len(set(indices))==2,'Private graph stream slots')
  for key in('cutoff','meta','count_arena','temp','status'):require(state['slots'][indices[0]][key].data_ptr()!=state['slots'][indices[1]][key].data_ptr(),'Private graph buffer storage')
  for phase in(0,1,0):
   for lane,(stream,graph,logits,starts,ends,output,width)in enumerate(holders):
    with torch.cuda.stream(stream):
     logits.fill_(1.);logits[:,(phase+lane)*700+17:(phase+lane)*700+517]=2.;starts.fill_(17 if phase%2==0 else 7);ends.fill_(width if phase%2==0 else min(width,1025));graph.replay()
   torch.cuda.synchronize()
   for stream,graph,logits,starts,ends,output,width in holders:
    oracle(logits,starts,ends,output);idx=state['streams'][int(stream.cuda_stream)];require(bool((state['slots'][idx]['status'][:16,0]==0).all().item())and guards(),'Changed graph rows/guards')
  report['cases'].append(dict(kind='private_graph',passed=True,streams=2,changed_input_starts_ends=True,phases=[0,1,0],widths=[4097,65535]));report['private_graphs_changed_widths']=True;save()
  for width in(4097,32769,65536):
   n=1024;logits=torch.randn((n,width),device='cuda');starts=torch.zeros(n,device='cuda',dtype=torch.int32);ends=torch.full((n,),width,device='cuda',dtype=torch.int32);output=torch.empty((n,512),device='cuda',dtype=torch.int32);status=torch.empty((n,4),device='cuda',dtype=torch.int32);buffers=kernel.allocate(n,width,'cuda')
   native(logits,starts,ends,output,n,width,1,512);reference=output.clone();rs=torch.empty_like(status);kernel.repair(logits,starts,ends,output,status,buffers);torch.cuda.synchronize();samples=[]
   def parent_repair():parent._repair[(n,)](logits,starts,ends,reference,rs,width,width,1,triton.next_power_of_2(width),num_warps=8)
   def tiled_repair():kernel.repair(logits,starts,ends,output,status,buffers)
   parent_repair();torch.cuda.synchronize();require(torch.equal(reference,output)and torch.equal(rs,status),'Timing inputs original output/status exact')
   for repeat in range(5):
    values={};order=('parent','tiled')if repeat%2==0 else('tiled','parent')
    for label in order:
     action=parent_repair if label=='parent'else tiled_repair;a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);a.record()
     for rep in range(20):action()
     b.record();b.synchronize();values[label]=a.elapsed_time(b)/20
    samples.append(dict(order=order,ms=values))
   medians={label:statistics.median(row['ms'][label]for row in samples)for label in('parent','tiled')}
   report['timings'].append(dict(width=width,rows=n,samples=samples,median_ms=medians,speedup=medians['parent']/medians['tiled'],scope='isolated repair timing, not formal throughput'));save()
  require(not failures and not state['failures']and guards(),'No wrapper failures');report.update(passed=True,complete=True,ended=time.time());save()
 except BaseException as error:
  report.update(error_type=type(error).__name__,error=str(error),traceback=traceback.format_exc(),ended=time.time());save();raise
 print(json.dumps(report),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-gpu',action='store_true');p.add_argument('--results',type=Path);a=p.parse_args()
 if not a.run_gpu:print(json.dumps(dict(run=False,GPU_used=False,network=False,cases=35)))
 else:require(a.results is not None,'Explicit fresh results');run(a.results.resolve())

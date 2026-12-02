"""Root-owned isolated FC2 A/B; default invocation is a CPU plan only."""
from pathlib import Path
import argparse,hashlib,json,os,statistics,subprocess,sys,time
ROOT=Path(__file__).resolve().parent;TASK4=ROOT.parents[2]

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--execute',action='store_true');p.add_argument('--gpu',type=int,choices=range(0,4),default=0)
 p.add_argument('--output',type=Path);p.add_argument('--source-m',type=int,nargs='+',choices=[16,64,128],default=[16,64,128])
 p.add_argument('--experts',type=int,choices=[8,64],default=8)
 p.add_argument('--modes',nargs='+',choices=['store','atomic'],default=['store','atomic'])
 p.add_argument('--tile-pattern',choices=['single','ragged'],default='ragged')
 p.add_argument('--scale-layout',choices=['scalar','per_expert','both'],default='both')
 p.add_argument('--iterations',type=int,default=10);p.add_argument('--rounds',type=int,default=7)
 a=p.parse_args()
 if not a.execute:
  print(json.dumps(dict(status='not_executed',GPU_used=False,source_m=a.source_m,modes=a.modes,experts=a.experts,scope='materialized W4A8 FC2 source16/64/128, native N256-packed weights, FP32 routing scales, plain/atomic epilogue; no automatic model patch')));return
 if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise RuntimeError('Exactly one matching physical GPU0-3 is required')
 if not a.output or a.output.exists()or not a.output.resolve().is_relative_to(TASK4/'results'):raise RuntimeError('Fresh task4/results output required')
 if a.iterations<1 or a.rounds<3:raise RuntimeError('iterations>=1 and rounds>=3 required')
 busy=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 if busy:raise RuntimeError('GPU allocation0-3 is occupied; no service signalled')
 manifest=json.loads((ROOT/'manifest.json').read_text())
 for name,want in manifest['sources'].items():
  if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=want:raise RuntimeError('Source drift: '+name)
 a.output.mkdir(parents=True);sys.path.insert(0,str(ROOT.parent))
 for key,name in [('XDG_CACHE_HOME','xdg'),('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','torch'),('TRITON_CACHE_DIR','triton'),('CUDA_CACHE_PATH','cuda'),('B12X_COMPILE_CACHE_DIR','b12x'),('CUTE_DSL_CACHE_DIR','cute')]:
  d=ROOT/'cache/gpu-gate'/name;d.mkdir(parents=True,exist_ok=True);os.environ[key]=str(d)
 os.environ['TASK4_RUNTIME']='0';os.environ['PYTHONDONTWRITEBYTECODE']='1'
 import torch,cutlass,cutlass.cute as cute,cuda.bindings.driver as cuda
 from cutlass.base_dsl.compiler import CompileCallable,OptLevel
 from b12x._lib.utils import make_ptr,current_cuda_stream
 from b12x.moe._shared.kernels.w4a8_phase2 import W4A8MaterializedPhase2Kernel as Reference
 from task4_fc2_metadata.candidate import W4A8MaterializedPhase2Kernel as Candidate
 from task4_fc2_metadata.gate_launch import Launch
 torch.cuda.set_device(0);torch.manual_seed(211121)
 props=torch.cuda.get_device_properties(0)
 if (props.major,props.minor,props.multi_processor_count)!=(12,0,188):raise RuntimeError('Pinned SM120/188SM hardware required')
 compiler=CompileCallable(OptLevel(2))
 E,H,I=a.experts,4096,2048;NT=I//128;WT=H//256
 dtypes=[cutlass.Uint32,cutlass.Uint32,cutlass.Uint32,cutlass.BFloat16,cutlass.Int32,cutlass.Float32,cutlass.Int32,cutlass.Int32,cutlass.Int32,cutlass.Float32,cutlass.Float32,cutlass.Uint32]
 def ptr(dtype,t=None):return make_ptr(dtype,16 if t is None else t.data_ptr(),cute.AddressSpace.gmem,assumed_align=16)
 cases=[];timings=[]
 report=dict(status='running',GPU_used=True,gpu=a.gpu,source=manifest,cases=cases,timings=timings,model_tested=False,formal_throughput_claim=None)
 def emit(stage,**kw):
  row={'stage':stage,**kw};print(json.dumps(row),flush=True)
  with (a.output/'progress.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
  (a.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
 # Weight nibble planes are valid E2M1 values including signs, consumed in the
 # native prepacked layout. Scale bytes are valid finite UE8M0 exponents.
 weight_bytes=torch.randint(0,256,(E*WT*NT*4096*4,),device='cuda',dtype=torch.uint8)
 weights=weight_bytes.view(torch.uint32)
 bscales=torch.full((E*WT*NT*256,),0x78787878,device='cuda',dtype=torch.uint32)
 saved_weight_bytes=weight_bytes.clone()
 for source_m in a.source_m:
  counts=[1]*E if a.tile_pattern=='single'else[0,1,2,3,1,3,2,1]*(E//8)
  bases_cpu=[0]
  for n in counts:bases_cpu.append(bases_cpu[-1]+n)
  ST=bases_cpu[-1];rows=ST*source_m;inter_words=rows*(I+I//32)//4
  tile_experts=[e for e,count in enumerate(counts)for _ in range(count)]
  intermediate=torch.empty(inter_words,device='cuda',dtype=torch.uint32)
  ib=intermediate.view(torch.uint8);payload=ib[:rows*I];sfa=ib[rows*I:]
  original_payload=torch.randn(rows*I,device='cuda').mul_(.5).to(torch.float8_e4m3fn).view(torch.uint8)
  tokenmap=torch.arange(rows,device='cuda',dtype=torch.int32)
  route=torch.ones(rows,device='cuda',dtype=torch.float32)
  experts=torch.tensor(tile_experts,device='cuda',dtype=torch.int32).repeat_interleave(NT)
  valid=torch.full((ST*NT,),source_m,device='cuda',dtype=torch.int32)
  bases=torch.tensor(bases_cpu,device='cuda',dtype=torch.int32)
  alpha=torch.linspace(.625,1.375,E,device='cuda');dummy=torch.zeros(1,device='cuda',dtype=torch.uint32)
  owners=[torch.empty(rows*H*2+8192,device='cuda',dtype=torch.uint8)for _ in range(2)]
  outputs=[o[4096:-4096].view(torch.bfloat16).view(rows,H)for o in owners]
  scratch=(intermediate,weights,bscales,tokenmap,route,experts,valid,bases,alpha,dummy)
  layouts=[False,True]if a.scale_layout=='both'else[a.scale_layout=='per_expert']
  for per_expert in layouts:
   global_scale=torch.linspace(.5,1.5,E,device='cuda')if per_expert else torch.tensor([.875],device='cuda')
   for mode in a.modes:
    funcs=[]
    for label,cls in [('reference',Reference),('candidate',Candidate)]:
     emit('compile',source_m=source_m,mode=mode,global_scale='expert'if per_expert else'scalar',label=label)
     funcs.append(compiler(Launch(cls(source_tile_m=source_m,deterministic_output=mode=='store'),E,source_m,ST,per_expert_global=per_expert),*[ptr(d)for d in dtypes],cutlass.Int32(props.multi_processor_count),current_cuda_stream()))
    def tensors(which):return[intermediate,weights,bscales,outputs[which],tokenmap,route,experts,valid,bases,alpha,global_scale,dummy]
    def call(which):funcs[which](*[ptr(d,t)for d,t in zip(dtypes,tensors(which))],props.multi_processor_count,current_cuda_stream())
    def reset_outputs():
     for own,out in zip(owners,outputs):own.fill_(0xa5);out.zero_()if mode=='atomic'else None
    def compare(name,changed=False,analytic_zero=False,allow_collision=False,analytic_constant=None):
     for own in owners:
      assert bool((own[:4096]==0xa5).all()and(own[-4096:]==0xa5).all()),'output guard corrupted'
     exact=torch.equal(outputs[0].view(torch.uint8),outputs[1].view(torch.uint8))
     if not exact:
      diff=(outputs[0].view(torch.uint8)!=outputs[1].view(torch.uint8)).nonzero();emit('mismatch',source_m=source_m,mode=mode,case=name,count=diff.shape[0],first=diff[:16].tolist())
     assert exact,(source_m,mode,name)
     # Independently enumerate published output destinations; invalid routes
     # deliberately contain wild token IDs to expose an unguarded metadata read.
     valid_cpu=valid[::NT].cpu().tolist();map_cpu=tokenmap.cpu().tolist();touched=[False]*rows
     for tile,n in enumerate(valid_cpu):
      for local in range(max(0,min(source_m,n))):touched[map_cpu[tile*source_m+local]]=True
     untouched=torch.tensor([not x for x in touched],device='cuda',dtype=torch.bool)
     if bool(untouched.any()):
      expected=0 if mode=='atomic'else 0xa5
      for out in outputs:assert bool((out[untouched].view(torch.uint8)==expected).all()),'invalid output row modified'
     live=torch.tensor(touched,device='cuda',dtype=torch.bool)
     if bool(live.any()):
      for out in outputs:
       assert bool(torch.isfinite(out[live]).all()),'nonfinite live output'
       if analytic_zero:assert bool((out[live]==0).all()),'zero algebra violated'
       if analytic_constant is not None:assert bool((out[live]==analytic_constant).all()),'constant algebra violated'
     # Input allocations must be untouched by both complete kernels.
     assert all(torch.equal(t.view(torch.uint8),s.view(torch.uint8))for t,s in zip((*scratch,global_scale),snapshots)),'input mutated'
     cases.append(dict(source_m=source_m,mode=mode,case=name,per_expert_global=per_expert,exact_output_bytes=True,output_guards=True,untouched_invalid_rows=True,inputs_unchanged=True,changed_inputs=changed,analytic_zero=analytic_zero,collision_order_sensitive=allow_collision))
     emit('numeric_pass',**cases[-1])
    def prepare(name):
     payload.copy_(original_payload);sfa.fill_(127);weight_bytes.copy_(saved_weight_bytes);bscales.fill_(0x78787878)
     tokenmap.copy_(torch.randperm(rows,device='cuda',dtype=torch.int32));route.copy_(torch.linspace(-.75,1.25,rows,device='cuda'));valid.fill_(source_m)
     if name=='partial':
      lengths=[min(source_m,[0,1,7,8,15,16,17,31,32,33,63,64,65,127,128][i%15])for i in range(ST)]
      valid.copy_(torch.tensor(lengths,device='cuda',dtype=torch.int32).repeat_interleave(NT))
     elif name=='zero_rows':valid.zero_()
     elif name=='zero_input':payload.zero_()
     elif name=='zero_route':route.zero_()
     elif name=='mixed_scale':
      sfa.copy_(torch.randint(123,132,sfa.shape,device='cuda',dtype=torch.uint8))
      sb=torch.randint(118,127,(bscales.numel()*4,),device='cuda',dtype=torch.uint8);bscales.copy_(sb.view(torch.uint32))
     elif name=='expert_tail':
      lengths=[]
      for e,n in enumerate(counts):
       lengths.extend([source_m]*max(0,n-1))
       if n:lengths.append((e*17+1)%(source_m+1))
      valid.copy_(torch.tensor(lengths,device='cuda',dtype=torch.int32).repeat_interleave(NT))
     elif name in ['constant','exact_collision']:
      # Powers-of-two values yield exact BF16 sum despite atomic arrival order.
      tokenmap.copy_(torch.arange(rows,device='cuda',dtype=torch.int32)//2 if name=='exact_collision'else torch.randperm(rows,device='cuda',dtype=torch.int32))
      payload.fill_(0x38);sfa.fill_(127);weights.fill_(0x22222222);bscales.fill_(0x78787878);route.fill_(1 if name=='exact_collision'else .25);alpha.fill_(1 if name=='exact_collision'else 2);global_scale.fill_(1 if name=='exact_collision'else .5)
     # Poison inactive physical-row metadata after all other transforms.
     vc=valid[::NT].cpu().tolist()
     poison=[tile*source_m+j for tile,n in enumerate(vc)for j in range(max(0,n),source_m)]
     if poison:
      pi=torch.tensor(poison,device='cuda',dtype=torch.int64);tokenmap[pi]=2147483647;route[pi]=float('nan')
    def snapshot():return[t.clone()for t in (*scratch,global_scale)]
    names=['full','constant','partial','zero_rows','zero_input','zero_route','mixed_scale','expert_tail']
    if mode=='atomic':names.append('exact_collision')
    for name in names:
     alpha.copy_(torch.linspace(.625,1.375,E,device='cuda'));global_scale.copy_(torch.linspace(.5,1.5,E,device='cuda')if per_expert else torch.tensor([.875],device='cuda'))
     prepare(name);snapshots=snapshot();reset_outputs();call(0);call(1);torch.cuda.synchronize()
     compare(name,analytic_zero=name in ['zero_input','zero_route'],allow_collision=name=='exact_collision',analytic_constant=32 if name=='exact_collision'else(4 if name=='constant'else None))
    prepare('full');alpha.copy_(torch.linspace(.625,1.375,E,device='cuda'));global_scale.fill_(.875)
    graphs=[]
    for i in [0,1]:
     reset_outputs();call(i);torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
     with torch.cuda.graph(g):call(i)
     graphs.append(g)
    previous=None
    for step in [1,2]:
     prepare('partial'if step==2 else'full');payload.copy_(torch.randn(rows*I,device='cuda').mul_(.125*step).to(torch.float8_e4m3fn).view(torch.uint8));route.mul_(.25*step)
     sfa.fill_(126+step);bscales.fill_(0x77777777+step*0x01010101);alpha.mul_(.75)
     snapshots=snapshot();reset_outputs()
     for g in graphs:g.replay()
     torch.cuda.synchronize();compare('graph_changed_'+str(step),changed=True)
     if previous is not None:assert not torch.equal(previous,outputs[0]),'changed-input graph replay stayed stale'
     previous=outputs[0].clone()
    prepare('full');route.fill_(.0001);alpha.fill_(.125);global_scale.fill_(.125);snapshots=snapshot();reset_outputs()
    def measure(g):
     for _ in range(3):g.replay()
     s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True);s.record()
     for _ in range(a.iterations):g.replay()
     e.record();e.synchronize();return s.elapsed_time(e)/a.iterations
    samples=[]
    for rnd in range(a.rounds):
     row={}
     for i in ([0,1]if rnd%2==0 else[1,0]):outputs[i].zero_()if mode=='atomic'else None;row['reference_ms'if i==0 else'candidate_ms']=measure(graphs[i])
     samples.append(row)
    ref=[x['reference_ms']for x in samples];cand=[x['candidate_ms']for x in samples]
    timing=dict(source_m=source_m,mode=mode,per_expert_global=per_expert,experts=E,source_tiles=ST,rows=rows,tile_pattern=a.tile_pattern,samples=samples,reference_median_ms=statistics.median(ref),candidate_median_ms=statistics.median(cand),speedup=statistics.median(ref)/statistics.median(cand),reference_cv=statistics.stdev(ref)/statistics.mean(ref),candidate_cv=statistics.stdev(cand)/statistics.mean(cand))
    timings.append(timing);emit('timing',**timing)
 report['status']='passed';emit('complete',summary=str(a.output/'summary.json'))
if __name__=='__main__':main()

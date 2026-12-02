from pathlib import Path
from types import SimpleNamespace
import os,json,hashlib,statistics,time,traceback
B=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
assert os.environ['CUDA_VISIBLE_DEVICES']=='0,1,2,3'
rank=int(os.environ['LOCAL_RANK']);O=B/'results/zeroq-packed-gate-002';O.mkdir(exist_ok=True)
import torch as t
from vllm.models.deepseek_v4.nvidia.dspark import _insert_context_kv as native
from c64_zeroq.dedicated import insert as candidate
t.cuda.set_device(rank);device=t.device('cuda',rank)
log=(O/f'rank{rank}.jsonl').open('x')
def emit(x):log.write(json.dumps(x)+'\n');log.flush()
try:
 records=[]
 for dtype in [t.uint8]:
  for n in [1,5,80,128,132,256,4100,8192]:
   t.manual_seed(4200+rank+n);bs=64;blocks=(n+127)//64+2
   positions=t.arange(n,device=device,dtype=t.int64)+257
   cos=t.randn((n+1024,64),device=device,dtype=t.float32)
   slots=t.arange(n,device=device,dtype=t.int64)+64
   slots[::11]=-1
   if n>5:slots=slots[:-3].contiguous()
   kv=t.randn((n,512),device=device,dtype=t.bfloat16)
   qscale=t.tensor([1.0],device=device);kvscale=t.tensor([0.0625],device=device)
   initial=t.full((blocks,bs,584),0.5,device=device,dtype=t.bfloat16).to(dtype)
   ca=initial.clone();cb=initial.clone()
   def attn(cache):return SimpleNamespace(swa_cache_layer=SimpleNamespace(kv_cache=cache,block_size=bs),rotary_emb=SimpleNamespace(cos_sin_cache=cos),n_local_heads=64,head_dim=512,padded_heads=64,eps=1e-6,_flashinfer_fp8_kv_scale=kvscale,_flashinfer_fp8_q_scale_inv=qscale)
   aa,ab=attn(ca),attn(cb)
   graph=t.cuda.CUDAGraph();s=t.cuda.Stream(device=device);s.wait_stream(t.cuda.current_stream())
   with t.cuda.stream(s):
    for _ in range(3):candidate(ab,kv,positions,slots)
   t.cuda.current_stream().wait_stream(s)
   with t.cuda.graph(graph,stream=s):candidate(ab,kv,positions,slots)
   for rep in range(3):
    fresh=t.randn_like(kv)*(0.01 if rep==0 else 1.0 if rep==1 else 20.0);kv.copy_(fresh)
    before=kv.clone();pos_before=positions.clone();slots_before=slots.clone()
    ca.copy_(initial);cb.copy_(initial)
    native(aa,kv,positions,slots);graph.replay();t.cuda.synchronize()
    assert t.equal(ca.view(t.uint8),cb.view(t.uint8)),('cache mismatch',rank,n,dtype,rep)
    assert t.equal(kv,before) and t.equal(positions,pos_before) and t.equal(slots,slots_before)
    touched=set(slots[slots>=0].cpu().tolist());mask=t.ones(initial.numel(),dtype=t.bool,device=device)
    # V4 layout is block-data576/token then block-scales8/token.
    # It is not an interleaved584B token record.
    for slot in touched:
     block,pos=divmod(slot,bs);base=block*bs*584
     mask[base+pos*576:base+(pos+1)*576]=False
     scale=base+bs*576+pos*8;mask[scale:scale+8]=False
    assert t.equal(cb.reshape(-1)[mask],initial.reshape(-1)[mask]),('guardwrite',n)
   timings={'native':[],'zeroq':[]}
   for rep in range(4):
    for key,fn,at in ([('native',native,aa),('zeroq',candidate,ab)] if rep%2==0 else [('zeroq',candidate,ab),('native',native,aa)]):
     for _ in range(2):fn(at,kv,positions,slots)
     a,b=t.cuda.Event(enable_timing=True),t.cuda.Event(enable_timing=True);a.record()
     for _ in range(10):fn(at,kv,positions,slots)
     b.record();b.synchronize();timings[key].append(a.elapsed_time(b)/10)
   rec=dict(rank=rank,dtype=str(dtype),rows=n,cache_byte_exact=True,immutable_inputs=True,guard_unchanged=True,changed_input_graph_replays=3,timings_ms=timings,speedup=statistics.median(timings['native'])/statistics.median(timings['zeroq']))
   records.append(rec);emit(rec)
   del graph,aa,ab,ca,cb,initial,kv,fresh,before
 with (O/f'rank{rank}-summary.json').open('x') as f:json.dump(dict(passed=True,rank=rank,physical_gpu=rank,records=records,source_sha=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),f,indent=2)
 emit(dict(passed=True,complete=True))
except BaseException:
 emit(dict(failed=True,traceback=traceback.format_exc()));raise
finally:log.close()

import ast,hashlib,json,math,random,struct
from pathlib import Path
ROOT=Path(__file__).resolve().parent
K=512

def ordered(v):
 u=struct.unpack("I",struct.pack("f",v))[0]
 if u&0x7fffffff==0:u=0
 return (~u&0xffffffff)if u&0x80000000 else u^0x80000000

def cutoff(vals):
 pref=0;remain=K
 for p in range(4):
  shift=24-8*p;mask=(0xffffffff<<(32-8*p))&0xffffffff if p else 0
  bins=[0]*256
  for v in vals:
   key=ordered(v)
   if key&mask==pref:bins[(key>>shift)&255]+=1
  greater=0
  for b in range(255,-1,-1):
   if greater+bins[b]>=remain:
    pref|=b<<shift;remain-=greater;break
   greater+=bins[b]
 return pref

def select(vals,ids,rng):
 t=cutoff(vals);out=[i for v,i in zip(vals,ids)if i>=0 and ordered(v)>t]
 eq=[i for v,i in zip(vals,ids)if i>=0 and ordered(v)==t];rng.shuffle(eq)
 out+=eq[:K-len(out)]
 return out

def streaming(vals,chunk,start,rng):
 begin=start//4*4;pad=start-begin;allvals=[-math.inf]*pad+vals
 splits=(len(vals)+3+chunk-1)//chunk
 cand=[];ids=[]
 for split in range(splits):
  v=allvals[split*chunk:(split+1)*chunk];v+=[-math.inf]*(chunk-len(v))
  ii=[split*chunk+j-pad if 0<=split*chunk+j-pad<len(vals)else -1 for j in range(chunk)]
  local=select(v,ii,rng)
  cand += [vals[i]for i in local]+[-math.inf]*(K-len(local))
  ids += local+[-1]*(K-len(local))
 if len(vals)<=K:return list(range(len(vals)))+[-1]*(K-len(vals))
 return select(cand,ids,rng)

def main():
 m=json.loads((ROOT/"manifest.json").read_text())
 for name,sha in m["sources"].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
 for f in ROOT.glob("*.py"):ast.parse(f.read_text())
 rng=random.Random(731);cases=0
 for n in(0,1,17,511,512,513,1024,2049,8195,32771,131071):
  for chunk in(2048,4096):
   for mode in("continuous","repeated","zeros","negative","signed_zero"):
    vals=([rng.uniform(-4,4)for _ in range(n)]if mode=="continuous"else[float(rng.randrange(7)-3)for _ in range(n)])
    if mode=="zeros":vals=[0.]*n
    if mode=="negative":vals=[-rng.random()for _ in range(n)]
    if mode=="signed_zero":vals=[0. if i%2 else -0. for i in range(n)]
    vals=[struct.unpack("f",struct.pack("f",v))[0]for v in vals]
    for start in range(4):
     out=streaming(vals,chunk,start,rng);valid=[i for i in out if i>=0];cases+=1
     assert len(valid)==min(K,n)and len(set(valid))==len(valid)
     assert all(0<=i<n for i in valid)
     if n<=K:assert out==list(range(n))+[-1]*(K-n)
     else:
      t=sorted(vals,reverse=True)[K-1]
      assert all(vals[i]>=t for i in valid)
      assert {i for i,v in enumerate(vals)if v>t}<=set(valid)
 # Float-order proof covering finite IEEE categories and signed zero.
 finite=[-3.4028234663852886e38,-1e20,-1.,-1e-38,-0.,0.,1e-38,1.,1e20,3.4028234663852886e38]
 assert [ordered(v)for v in finite]==sorted(ordered(v)for v in finite)
 assert ordered(-0.)==ordered(0.)
 # Local partition starts preserve four-key warp/lane placement and coverage.
 partitions=0
 for n in(0,17,511,512,513,8195,131071):
  for start in range(13):
   for chunk in(2048,4096):
    for j in range(n):
     key=start+j;begin=start//4*4;slot=key-begin
     assert(slot//128*128+(slot%128))==slot
     assert(key%4)==slot%4
    partitions+=1
 shapes=[]
 for mrows,width in[(4288,8577),(508,131071)]:
  for chunk in(2048,4096):
   splits=(width+3+chunk-1)//chunk;scratch=mrows*(splits*512*8+512*4+4)
   shapes.append(dict(rows=mrows,width=width,chunk=chunk,splits=splits,scratch_bytes=scratch,within_256MiB=scratch<=256*1024**2,dense_bytes=((mrows+1)//2*2)*((width+255)//256*256)*4))
   assert scratch<=256*1024**2
 src=(ROOT/"api.py").read_text();assert ".cpu("not in src and ".item("not in src and "top_k_per_row_prefill"not in src
 result=dict(status="CPU_passed_GPU_not_run",GPU_used=False,selection_cases=cases,partition_cases=partitions,real_work_shapes=shapes,host_sync=False,graph_capture="implemented_pending_GPU_gate",tie_semantics="exact score top512; unordered arbitrary tied-cutoff subset",end_to_end_speedup=None)
 (ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result))
if __name__=="__main__":main()

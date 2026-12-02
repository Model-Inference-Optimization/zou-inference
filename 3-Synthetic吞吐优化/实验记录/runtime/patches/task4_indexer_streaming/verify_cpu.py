from pathlib import Path
import ast,hashlib,json,random
ROOT=Path(__file__).resolve().parent

def main():
 m=json.loads((ROOT/'manifest.json').read_text())
 for name,sha in m['sources'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
 for f in ROOT.glob('*.py'):ast.parse(f.read_text())
 addresses=0
 for rows in (64,128):
  seen=set()
  for row in range(rows):
   for col in range(0,128,16):
    linear=row*128+col;addr=linear^((linear>>3)&0x70)
    ctx_addr=row*128+(col^(((row*128)>>3)&0x70))
    assert addr==ctx_addr and addr%16==0 and 0<=addr<rows*128
    assert addr not in seen;seen.add(addr);addresses+=1
 rng=random.Random(731);topk_tests=0
 for length in (0,1,17,511,512,513,2049,8195):
  for chunk in (512,2048,4096):
   values=[rng.randrange(-13,14)for _ in range(length)];candidates=[]
   for start in range(0,length,chunk):candidates+=sorted(values[start:start+chunk],reverse=True)[:512]
   assert sorted(candidates,reverse=True)[:512]==sorted(values,reverse=True)[:512];topk_tests+=1
 partitions=0
 for start in (0,1,2,3,123,8193):
  for length in (0,17,512,2049,8195):
   for chunk in (2048,4096):
    splits=(max(1,length)+3+chunk-1)//chunk;begin=(start//4)*4
    seen=[key for split in range(splits)for key in range(begin+split*chunk,begin+(split+1)*chunk)if start<=key<start+length]
    assert seen==list(range(start,start+length));partitions+=1
 result=dict(status='CPU_passed_GPU_not_run',GPU_used=False,swizzle_addresses=addresses,topk_multiset_tests=topk_tests,partition_tests=partitions,
  exactness_scope='CPU partition/topK theorem and source closure, not device arithmetic',
  threshold_ties='current backend uses atomic append/insertion order; exact selected ID parity is not guaranteed at tied cutoff',end_to_end_speedup=None)
 (ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()

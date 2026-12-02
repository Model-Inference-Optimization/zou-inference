import ast,hashlib,json,math,random
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def protocol(values,chunk,k=512):
 if any(not math.isfinite(v)for v in values):return True,None
 if len(values)<=k:return False,list(range(len(values)))+[-1]*max(0,k-len(values))
 candidates=[];discarded=[]
 for start in range(0,len(values),chunk):
  part=sorted([(v,start+i)for i,v in enumerate(values[start:start+chunk])],reverse=True)
  candidates+=part[:k];discarded.append(part[k][0]if len(part)>k else -math.inf)
 selected=sorted(candidates,reverse=True)[:k];threshold=selected[-1][0]
 gt=sum(v>threshold for v,i in candidates);eq=sum(v==threshold for v,i in candidates)
 bad=not math.isfinite(threshold)or gt+eq!=k or any(v>=threshold for v in discarded)
 return bad,[i for v,i in selected]

def main():
 m=json.loads((ROOT/'manifest.json').read_text())
 for name,sha in m['sources'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
 for f in ROOT.glob('*.py'):ast.parse(f.read_text())
 rng=random.Random(731);cases=0;fallback=0;safe=0
 for n in (0,1,17,511,512,513,1024,2049,8195):
  for chunk in (2048,4096):
   for mode in ('unique','ties','all_equal','nan','inf'):
    vals=([rng.random()+i*1e-7 for i in range(n)]if mode=='unique'else[rng.randrange(9)for _ in range(n)])
    if mode=='all_equal':vals=[0.]*n
    if mode=='nan'and n:vals[n//2]=math.nan
    if mode=='inf'and n:vals[n//2]=math.inf
    bad,ids=protocol(vals,chunk);cases+=1
    if bad:fallback+=1
    else:
     safe+=1
     if n<=512:assert ids==list(range(n))+[-1]*max(0,512-n)
     elif all(math.isfinite(v)for v in vals):
      expected={i for v,i in sorted([(v,i)for i,v in enumerate(vals)],reverse=True)[:512]}
      assert set(ids)==expected
    if n>512 and mode in ('all_equal','nan','inf'):assert bad,(n,chunk,mode)
 # No false safe when a tied cutoff spans selected/nonselected scores.
 for n in (513,1024,2049,8195):
  for chunk in (2048,4096):
   vals=[3.]*511+[2.]+[1.]*(n-512);bad,ids=protocol(vals,chunk);assert not bad
   vals=[3.]*511+[2.]*2+[1.]*(n-513);bad,ids=protocol(vals,chunk);assert bad
 result=dict(status='CPU_passed_GPU_not_run',GPU_used=False,protocol_cases=cases,flagged_fallback_cases=fallback,unambiguous_cases=safe,
  exactness='unchanged selected set iff no cutoff ambiguity; actual original function for flagged rows',
  ordering='top512 output unordered; original tie subset remains nondeterministic',host_sync=True,graph_capturable=False,end_to_end_speedup=None)
 (ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
if __name__=='__main__':main()

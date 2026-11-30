"""CPU-only independent epilogue addressing, source invariance and SASS evidence."""
from pathlib import Path
from collections import Counter
import ast,hashlib,itertools,json,math,re,struct
ROOT=Path(__file__).resolve().parent
REFERENCE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x/moe/_shared/kernels/w4a8_phase2.py')
def f32(x):return struct.unpack('<f',struct.pack('<f',x))[0]
def methods(path):
 tree=ast.parse(path.read_text());klass=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='W4A8MaterializedPhase2Kernel')
 return{n.name:n for n in klass.body if isinstance(n,ast.FunctionDef)}
def main():
 ref,cand=methods(REFERENCE),methods(ROOT/'candidate.py')
 same=[]
 for name in ref:
  if name in ['__init__','_run_task']:continue
  assert ast.dump(ref[name])==ast.dump(cand[name]),name;same.append(name)
 def compute_prefix(fn):
  for i,n in enumerate(fn.body):
   if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='scatter_n'for t in n.targets):return ast.dump(ast.Module(body=fn.body[:i],type_ignores=[]))
 assert compute_prefix(ref['_run_task'])==compute_prefix(cand['_run_task'])
 cases=0;stores=0;skipped=0
 for source_m in [16,64,128]:
  tile_m=16 if source_m==16 else 64
  for source_tile,half,valid,warp,lane in itertools.product([0,1,12],range(source_m//tile_m),[0,1,7,8,15,16,17,31,32,33,63,64],range(4),range(32)):
   valid=min(valid,tile_m);q=lane>>2;c=lane&3;physical_base=source_tile*source_m+half*tile_m
   col_base=7*128+warp*32+c*2;original=[];hoisted=[]
   for nt in range(4):
    for blk in range(tile_m//16):
     for side in [0,1]:
      row=blk*16+q+side*8
      if row<valid:
       physical=physical_base+row;tok=(physical*17+23)%4096
       original.append((physical,2*(tok*4096+col_base+nt*8)))
   cached={}
   for blk,side in itertools.product(range(tile_m//16),range(2)):
    row=blk*16+q+side*8
    if row<valid:
     physical=physical_base+row;tok=(physical*17+23)%4096;cached[blk,side]=(physical,2*(tok*4096+col_base))
   for nt,blk,side in itertools.product(range(4),range(tile_m//16),range(2)):
    if (blk,side)in cached:
     physical,address=cached[blk,side];hoisted.append((physical,address+nt*16))
    else:skipped+=1
   assert original==hoisted
   assert all(address%4==0 for _,address in hoisted)
   cases+=1;stores+=len(hoisted)
 # Exact FP32 expression order, including signed route scales and zero.
 for alpha,g,route,acc in itertools.product([.125,.625,1.,1.375],[.5,.875,1.5],[-.75,0.,.25,1.25],[-448.,-1.,0.,1.,448.]):
  old=f32(f32(f32(alpha*g)*route)*acc)
  scale=f32(f32(alpha*g)*route);new=f32(scale*acc)
  assert struct.pack('<f',old)==struct.pack('<f',new)
 compile_data=json.loads((ROOT/'compile-cpu-evidence.json').read_text())
 assert not compile_data['driver_calls_attempted']and not compile_data['GPU_launched']
 comparisons=[]
 for m,mode,g in itertools.product([16,64,128],[True,False],[False,True]):
  pair=[next(x for x in compile_data['rows']if x['label']==label and x['source_m']==m and x['deterministic']==mode and x['per_expert_global']==g)for label in ['reference','candidate']]
  entries=[next(a for a in r['artifacts']if a['path'].endswith('.cubin'))for r in pair]
  # Parse scalar and uniform predicate instructions, plus unpredicated ones.
  ops=[];resources=[]
  for e in entries:
   sass=Path(e['path']).with_suffix('.sass').read_text()
   opcodes=re.findall(r'/\*[0-9a-f]+\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9.]+)',sass)
   ops.append(Counter(opcodes))
   resource={k:int(v)for k,v in re.findall(r'(REG|STACK|SHARED|LOCAL):(\d+)',e['resources'])};resources.append(resource)
  assert resources[0]==resources[1]and resources[0]['STACK']==0 and resources[0]['LOCAL']==0
  assert ops[1]['LDG.E']<ops[0]['LDG.E']and sum(ops[1].values())<sum(ops[0].values())
  ptx=[next(a for a in r['artifacts']if a['path'].endswith('.ptx'))for r in pair]
  for key in ['mma_count','cp_async_count','bar_sync_count']:assert ptx[0][key]==ptx[1][key]
  comparisons.append(dict(source_m=m,mode='store'if mode else'atomic',per_expert_global=g,
    static_instructions=[sum(o.values())for o in ops],LDG=[o['LDG.E']for o in ops],FMUL=[o['FMUL']for o in ops],IMAD_WIDE=[o['IMAD.WIDE']for o in ops],LEA=[o['LEA']for o in ops],resources=resources,dynamic_shared=[r['dynamic_shared_bytes']for r in pair],mma_count=ptx[0]['mma_count']))
 result=dict(status='CPU_source_address_and_offline_compile_passed',GPU_executed=False,address_cases=cases,ordered_valid_stores=stores,predicated_invalid_stores=skipped,unchanged_methods=same,unchanged_compute_prefix=True,comparisons=comparisons,semantic_limit='No GPU numeric, model correctness or speedup conclusion. Atomic collisions may change arrival order; dedicated gate uses exact sums and unique routing for byte equality.')
 (ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()

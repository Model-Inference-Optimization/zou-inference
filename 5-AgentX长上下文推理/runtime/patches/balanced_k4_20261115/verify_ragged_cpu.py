"""Exercise the actual patched consensus, native slicing and real EP lane metadata."""
from __future__ import annotations
import ast,contextlib,io,json,runpy,sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as S
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from balanced_k4_20261115 import ragged_overlay as overlay
from balanced_k4_20261115.ragged_policy import plan
# Reuse the native-source CPU fixtures; they execute catalogue and metadata code.
with contextlib.redirect_stdout(io.StringIO()):
 fixture=runpy.run_path(str(HERE/'verify_metadata_cpu.py'))
ns=fixture['ns'];ns['__name__']=__name__;cfg=fixture['cfg'];Mode=fixture['Mode'];Manager=fixture['Manager']
Desc=fixture['Desc'];candidate=fixture['candidate'];V=fixture['V']
@dataclass(frozen=True)
class RaggedSync(ns['DPSyncState']):
    task3_lane_counts: tuple=()
sync_fn=overlay.compiled_sync(ns,RaggedSync)

def execute_nodes(rel,names):
 tree=ast.parse((V/rel).read_text())
 nodes=[n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef)) and n.name in names]
 code=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
 exec(compile(ast.fix_missing_locations(code),str(V/rel),'exec'),ns)
ns['np']=np
execute_nodes('v1/worker/ubatch_utils.py',{'UBatchSlice','_pad_out_ubatch_slices','maybe_create_ubatch_slices'})
execute_nodes('v1/worker/gpu/ubatch_utils.py',{'create_ubatch_slices'})

vectors=[(8576,8576,8576,8576),(8342,8341,8310,160),(160,159,158,157),(1,160,160,8576),(4220,127,119,1140),(128,123,116,1140),(127,4216,1140,1140),
 (126,4220,1140,1140),(124,128,1137,8056),(4220,125,1136,377),
 (128,114,1140,118),(128,4206,1140,4212),(8192,8192,8192,8192),
 (1,128,1140,4212),(0,0,0,0),(128,128,128,128),(3,5,7,129)]
consensus=0;slice_cases=0;metadata_cases=0
for counts in vectors:
 matrix=torch.zeros((7,4),dtype=torch.int32)
 all_decode=max(counts)<=160
 for rank,t in enumerate(counts):
  n=min(32,t);q=5 if all_decode and t else None
  u=fixture['uniform'](n,t,q,True) if q else None
  d=candidate.dispatch(n,t,u,0,q)
  matrix[:,rank]=torch.tensor([t,d.cg_mode.value,u or 0,q or -1,1,n,0])
 ns['get_dp_group']=lambda:S(cpu_all_reduce_=lambda tensor:tensor.copy_(matrix))
 expected=plan(counts,2)
 for rank,t in enumerate(counts):
  n=min(32,t);q=5 if all_decode and t else None;u=int(matrix[2,rank]) or None
  desired=candidate.dispatch(n,t,u,0,q)
  d,s=sync_fn(candidate,desired,t,n,u,4,rank,max_query_len=q,
              parallel_config=cfg.parallel_config,allow_ubatching=True,uniform_decode=u==5)
  if expected.enabled:
   assert d.num_ubatches==2 and d.cg_mode==Mode.NONE and d.num_tokens==t
   assert tuple(s.num_tokens_across_dp.tolist())==counts and s.task3_lane_counts==expected.lanes
   lens=np.ones(n,dtype=np.int32);lens[0]+=t-n
   inp=S(num_tokens_after_padding=t,num_tokens=t,num_scheduled_tokens=lens,
         num_reqs_after_padding=n,num_reqs=n)
   slices=ns['create_ubatch_slices'](inp,2,None)
   assert [x.num_tokens for x in slices]==[lane[rank] for lane in expected.lanes]
   assert slices[0].token_slice.start==0 and slices[-1].token_slice.stop==t
   # Reconstruct every token exactly once, including queries cut by a boundary.
   covered=np.concatenate([np.arange(x.token_slice.start,x.token_slice.stop) for x in slices])
   assert np.array_equal(covered,np.arange(t));slice_cases+=1
   captures=[]
   class Metadata:
    @staticmethod
    def make(pc,local,across):
     captures.append((local,tuple(across.tolist())));return captures[-1]
   cns={'torch':torch,'DPMetadata':Metadata,'CUDAGraphMode':Mode,
        'create_forward_context':lambda *a,**kw:kw}
   build=overlay.make_contexts(lambda *a:None,cns,lambda:rank)
   obj=S(_task3_ragged_lane_counts=expected.lanes,parallel_config=cfg.parallel_config,vllm_config=cfg)
   contexts=build(obj,slices,[{},{}],[{},{}],[None,None])
   assert [v[1] for v in captures]==list(expected.lanes)
   assert all(c['dp_metadata']==captures[i] for i,c in enumerate(contexts));metadata_cases+=1
  else:
   assert not isinstance(s,RaggedSync)
  consensus+=1
# Covers arbitrary configured lane counts without increasing padding or losing rows.
partitions=0
for counts in vectors:
 for lanes in (2,3,4):
  p=plan(counts,lanes)
  if p.enabled:
   assert sum(sum(x) for x in p.lanes)==sum(counts)
   assert all(sum(x[r] for x in p.lanes)==counts[r] for r in range(4))
  partitions+=1
result={'passed':True,'consensus_rank_cases':consensus,'native_slice_cases':slice_cases,
 'real_lane_dp_metadata_cases':metadata_cases,'partition_cases':partitions,
 'additional_collectives':0,'gpu_qualified':False,'source':'actual pinned native consensus and slicing bodies',
 'known_unproven':['GPU attention on straddling requests','B12X EP ragged collectives','end-to-end throughput']}
(HERE/'ragged-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

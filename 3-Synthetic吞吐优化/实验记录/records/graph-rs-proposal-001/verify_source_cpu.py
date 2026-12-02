import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys

P=Path(__file__).resolve().parent
reference=P/'singlepacket002-reference.py.txt'
assert hashlib.sha256(reference.read_bytes()).hexdigest()=='250b937736bfbc708d7eb665ed6f53549f7fbfb0ad654c2640e8f983a8b7634e'
old=(P/'graph_rs001.py').read_bytes()
subprocess.check_output([sys.executable,'-B',str(P/'build_gate.py')],text=True)
assert (P/'graph_rs001.py').read_bytes()==old
s=old.decode();ast.parse(s)
required=[
 'BaselinePF=packet_pf.build_class(D)',
 'AsyncPF=graph_rs.build_class(D,BaselinePF)',
 "f['pf'].prepare_async(",
 "f['pf'].finalize_async(",
 "f['pf']._grs_stats['capture_whole']>0",
 "assert not any(k.startswith('parent_capture')",
 "for f in fixtures.values():f.update(f['graph_state'])",
 "for j in range(min(args.oracle_rows,counts[r]))",
 'native_shared_MLP_qualified=False',
 'native_DBO_threads_qualified=False',
 "for arm in ('sync','async','async','sync')",
 "actualsum=sum(z['partial'].double() for z in allsample).to(torch.bfloat16)",
 'shared_cpu_oracle',
 "'complete_routed_plus_shared_substitute':combined",
 "with torch.cuda.graph(graph,stream=streams[arm]):runboth(arm)",
 "with torch.cuda.graph(graph,stream=newstream):runboth(arm)",
 "torch.tanh(f['combined'],out=f['x'])",
]
for marker in required:assert marker in s,marker
assert 'class PacketPF' not in s and 'class PrequantPF' not in s
assert 'setattr' not in s and 'dbo_switch_to' not in s
for counts in [(80,80,80,80),(0,40,80,120),(1,40,80,120),(4175,80,80,80)]:
 for n in [1,2]:
  selected=[sum(counts[:r])+j for r in range(4) for j in range(min(n,counts[r]))]
  assert len(selected)==len(set(selected)) and max(selected)<sum(counts)
  samplecounts=[min(n,x) for x in counts]
  for r in range(4):
   positions=list(range(sum(samplecounts[:r]),sum(samplecounts[:r+1])))
   assert len(positions)==min(n,counts[r])
result=subprocess.check_output([sys.executable,'-B',str(P/'graph_rs001.py'),'--cpu-check'],text=True)
assert 'torch' not in sys.modules
print(json.dumps({'source_consistency':True,'markers':len(required),'zero_uneven_sample_layout':True,'torch_imported':False,'shape_check':json.loads(result),'GPU_executed':False},indent=2))

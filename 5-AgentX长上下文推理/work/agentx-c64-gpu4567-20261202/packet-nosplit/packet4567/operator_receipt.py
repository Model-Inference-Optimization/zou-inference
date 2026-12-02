from hashlib import sha256
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OPERATOR_GATE_MANIFEST='038dd780dbb22abe15c3070d5119f0ed28d19a8d1970e21bbdc114cab754210f'
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def validate(path):
 path=Path(path).resolve();require(path.parent.parent==Path('/home/zoujiarui/aiinfra/task4/results')and path.name=='summary.json','Own fresh wide operator receipt')
 v=json.loads(path.read_text());require(v.get('status')=='four_rank_two_private_lane_operator_gate_passed'and v.get('package_sha256')==OPERATOR_GATE_MANIFEST and v.get('physical_gpus')==[4,5,6,7],'Exact fresh wide package/GPU identity')
 ranks=v.get('records_by_rank',[]);require(len(ranks)==4 and {r.get('rank')for r in ranks}==set(range(4)),'All four fresh operator ranks')
 matrix=json.loads((ROOT/'gate-matrix.json').read_text());want={(tuple(c),d)for c in matrix for d in ('torch.int32','torch.int64')}
 for rank in ranks:
  require(rank.get('passed')is True,'Wide operator rank passed');cases=rank.get('cases',[])
  require(len(cases)==len(want)and {(tuple(c['counts']),c['id_dtype'])for c in cases}==want,'Exact expanded row/count/dtype matrix')
  for case in cases:
   require(len(case['checks'])==6,'A/B/A eager and live operator graph')
   kinds={'native','packet','fp8','bf16'}if sum(case['counts'])in(128,192,256,384,512)else {'native','fp8','bf16'}
   for pair in case['checks']:
    require(len(pair)==2,'Both private lanes')
    for lane in pair:
     require(set(lane)==kinds,'Exact paths by bounded packet layout rows')
     for stages in lane.values():
      require(set(stages)=={'route','partial','bf16_rs'},'Fullroute/partial/RS')
      for m in stages.values():require(m['finite']and m['relative_l2']<=.03 and m['cosine']>=.999,'Original numerical limits')
  witnesses=rank.get('compile_witness',[])
  require({r['path']for r in witnesses}=={'packet','fp8','bf16'}and all(r['deterministic_output']and r['register_epilogue']for r in witnesses),'Actual deterministic FC1 consumers')
 return dict(path=str(path),sha256=sha256(path.read_bytes()).hexdigest(),operator_package_sha256=OPERATOR_GATE_MANIFEST,all4_passed=True,full_model_qualified=False)

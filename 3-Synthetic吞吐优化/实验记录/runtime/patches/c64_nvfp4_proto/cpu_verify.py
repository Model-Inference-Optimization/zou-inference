"""Pure CPU conversion/actual checkpoint scale gate, no torch import."""
from pathlib import Path
import argparse,datetime,hashlib,json,sys
from scales import Checkpoint,FP4,conversion_for,convert_scale_bytes,e4m3_fraction
from fractions import Fraction

def main():
 a=argparse.ArgumentParser();a.add_argument('--model',type=Path);a.add_argument('--experts',type=int,default=64);a.add_argument('--start-expert',type=int,default=0);a.add_argument('--layer',type=int,default=0);a.add_argument('--output',type=Path,required=True);a=a.parse_args()
 tested=0;negatives=0
 for lo in range(-126,128):
  for spread in (0,1,3,8,16,17):
   hi=lo+spread
   if hi>127:continue
   raw=bytes(range(lo+127,hi+128));c=conversion_for(raw);out=convert_scale_bytes(raw,c)
   assert len(out)==len(raw)*2
   for i,b in enumerate(raw):
    assert out[i*2]==out[i*2+1]
    for v in FP4:assert Fraction(v)*Fraction(2)**(b-127)==Fraction(v)*e4m3_fraction(out[i*2])*Fraction(2)**c.shift
   tested+=1
 for raw in (bytes([0,254]),bytes([119,137]),bytes([255])):
  try:conversion_for(raw)
  except ValueError:negatives+=1
  else:raise AssertionError('Unrepresentable domain accepted')
 report=[]
 if a.model:report=Checkpoint(a.model).scales(a.layer,range(a.start_expert,a.start_expert+a.experts))
 assert 'torch' not in sys.modules
 r=dict(passed=True,cuda_initialized=False,torch_imported=False,exhaustive_power_domains=tested,negative_domains=negatives,
        exact16_fp4_values_per_actual_scale=True,packed_weight_payload_unchanged_by_design=True,
        weight_global_semantics='multiplier; native alpha=weight_multiplier/activation_reciprocal',
        layer=a.layer,experts=report,checked_actual_experts=len(report),
        activation_precision='intentionally new FP4 A1 and A2; not accuracy-qualified',
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob('*.py')},
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 with a.output.open('x') as f:json.dump(r,f,indent=2)
 print(json.dumps({k:v for k,v in r.items() if k not in ('experts','sources')},indent=2))
if __name__=='__main__':main()

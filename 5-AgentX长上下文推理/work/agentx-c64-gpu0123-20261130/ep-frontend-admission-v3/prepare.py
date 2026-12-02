"""CPU-only prepare one new root-controlled four-rank operator output."""
import argparse,json
from pathlib import Path
from gate import validate_counts,sha,HERE,RESULTS


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--counts',type=Path,required=True);p.add_argument('--results',type=Path,required=True);a=p.parse_args()
    value=validate_counts(json.loads(a.counts.read_text()))
    if not a.results.resolve().is_relative_to(RESULTS)or a.results.exists():raise ValueError('Fresh own output required')
    a.results.mkdir()
    plan=dict(counts=value,counts_sha256=sha(a.counts),package_manifest_sha256=sha(HERE/'manifest.json'),
        synthetic_operator_values=True,actual_observed_counts=True,full_AgRs_dispatch_replay=False,
        physical_gpus=[0,1,2,3],GPU_used=False,network_used=False)
    with(a.results/'admission-plan.json').open('x')as f:json.dump(plan,f,indent=2)
    print(json.dumps(plan,indent=2))

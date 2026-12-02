"""Gated exact EPdet+stablecutoff diagnostic config, no lifecycle."""
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from contracts import CANONICAL,PACKAGE,PINS,receipt,verify_sources


def build(run_id,gate_path):
    verify_sources();gate=receipt(gate_path)
    spec=importlib.util.spec_from_file_location('_stable_canonical_config',CANONICAL/'build_config.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    cfg=m.build(run_id);argv=cfg['argv'];i=argv.index('--worker-extension-cls')+1
    if argv[i]!='canonical.worker.CanonicalTopKWorker':raise RuntimeError('Exact canonical parent only')
    argv[i]='stablesel.worker.StableCutoffWorker'
    e=cfg['environment'];e['PYTHONPATH']=str(PACKAGE)+':'+e['PYTHONPATH']
    e.update(TASK4_STABLE_CUTOFF='1',TASK4_STABLE_CUTOFF_PACKAGE_SHA256=sha256((PACKAGE/'manifest.json').read_bytes()).hexdigest(),
             TASK4_STABLE_CUTOFF_GATE=gate['path'],TASK4_STABLE_CUTOFF_GATE_SHA256=gate['sha256'])
    cfg['provenance']['stable_cutoff']=dict(gate=gate,primitive_manifest=PINS[next(p for p in PINS if p.name=='stable-cutoff-primitive-v2')],
        diagnostic_only=True,selection_change='lowest local logical ID among equal exact cutoff scores',
        preallocated_status=True,max_rows=8576,max_width=65536,private_stream_slots=8,postrequest_status_required=True,
        numerical_limits=dict(relative_l2_max=.03,cosine_min=.999),formal_eligible=False)
    return cfg


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--gate',type=Path,required=True);a=p.parse_args()
    print(json.dumps(build(a.run_id,a.gate),indent=2))

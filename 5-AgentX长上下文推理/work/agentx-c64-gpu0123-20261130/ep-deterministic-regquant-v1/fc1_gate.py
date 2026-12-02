"""Root-only oneGPU nativeFC1det vs registerFC1det byte/timing gate; defaultplan."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT/'fc1det/parent-gpu-gate-source.txt'
SOURCE_SHA='56a64485d8897c3cd61876cd38e1a407a2e63010fc34166392f23ffacf7ff6f7'


def source():
    raw=SOURCE.read_bytes()
    if sha256(raw).hexdigest()!=SOURCE_SHA:raise RuntimeError('ExactFC1gate source')
    text=raw.decode()
    changes=[
        ('choices=range(4,8)','choices=range(0,4)'),
        ("if not args.results.resolve().is_relative_to(ROOT.parents[2]):raise SystemExit('Results must stay in task3')","if not args.results.resolve().is_relative_to(Path('/home/zoujiarui/aiinfra/task4/results')):raise SystemExit('Ownresults only')"),
        ('    from materialized_fc1_regquant_20261115.integration import verify_sources\n    manifest=verify_sources()',"    from epdiag.integration import verify\n    verify()\n    manifest={'generated_sha256':{'phase1_register.py':__import__('hashlib').sha256((ROOT/'fc1det/phase1_register.py').read_bytes()).hexdigest()}}"),
        ('from materialized_fc1_regquant_20261115.phase1_register import','from fc1det.phase1_register import'),
        ('from materialized_fc1_regquant_20261115.reference_phase1 import','from b12x.moe._shared.kernels.w4a8_phase1 import'),
        ('from materialized_fc1_regquant_20261115.gate_launch import','from fc1det.gate_launch import'),
        ("kernel=Klass(source_tile_m=source_m,num_topk=6,activation='silu')","kernel=Klass(source_tile_m=source_m,num_topk=6,activation='silu',deterministic_output=True)"),
        ("tokenmap=torch.randperm(rows,device='cuda',dtype=torch.int32)","tokenmap=torch.randperm(rows,device='cuda',dtype=torch.int32)*6+torch.arange(rows,device='cuda',dtype=torch.int32)%6"),
        ("tokenmap.copy_((tokenmap+17)%rows)","tokenmap.copy_(((tokenmap//6+17)%rows)*6+tokenmap%6)"),
        ('task3.materialized_fc1.regquant.','epdiag.materialized_fc1.regquant.det.'),
    ]
    for old,new in changes:
        if text.count(old)!=1:raise RuntimeError('FC1gate anchor drift '+repr(old))
        text=text.replace(old,new,1)
    return text


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--gpu',type=int,choices=range(4),default=0);p.add_argument('--output',type=Path);p.add_argument('--source-m',nargs='+',type=int,choices=[16,64,128],default=[128]);a=p.parse_args()
    if not a.run:print(json.dumps(dict(run=False,GPU_used=False,network=False,source_m=a.source_m,physical_gpu=a.gpu,scope='nativeFC1det vs registerFC1det pair-index mapping; no modelorformal')))
    else:
        if a.output is None or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise RuntimeError('Explicitfreshoutput+oneGPUmask')
        if any(k.startswith('TASK3_')for k in os.environ):raise RuntimeError('No inheritedlegacyruntime')
        oldargv=sys.argv
        try:
            sys.argv=[str(__file__),'--run-gpu','--gpu',str(a.gpu),'--results',str(a.output),'--source-m']+list(map(str,a.source_m))
            exec(compile(source(),str(SOURCE)+'::deterministic','exec'),dict(__name__='__main__',__file__=str(ROOT/'gpu-gate-source.py')))
        finally:sys.argv=oldargv

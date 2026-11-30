#!/usr/bin/env python3
"""Read-only publication SHA audit. Standard library only, no GPU probes."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

CANONICAL=Path('/home/zoujiarui/aiinfra/task4')
TASK3=Path('/home/zoujiarui/aiinfra/task3')
PEAK='agentx-peak006-prefillinterval8-sharedadmission6144-20261127'

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024**2),b''):h.update(chunk)
    return h.hexdigest()

def inside(root,relative):
    p=PurePosixPath(relative)
    if not relative or p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe manifest path')
    result=(Path(root)/relative).resolve()
    if not result.is_relative_to(Path(root).resolve()):raise ValueError('Manifest path escapes root')
    return result

def mapped(path,root,task3):
    p=Path(path)
    if p.is_relative_to(CANONICAL):return Path(root)/p.relative_to(CANONICAL)
    if p.is_relative_to(TASK3):return Path(task3)/p.relative_to(TASK3)
    raise ValueError('Unrecognized dependency root '+str(p))

def verify_archive(root,task3=TASK3,*,dependencies=False):
    root=Path(root).resolve();rows=json.loads((root/'SOURCE-MANIFEST.json').read_text())
    if not isinstance(rows,list) or not rows:raise ValueError('Nonempty SOURCE-MANIFEST list required')
    seen=set()
    for row in rows:
        p=inside(root,row['path'])
        if row['path'] in seen:raise ValueError('Duplicate manifest path')
        seen.add(row['path'])
        if not p.is_file() or p.stat().st_size!=row['bytes'] or digest(p)!=row['sha256']:
            raise ValueError('Source archive drift '+row['path'])
    base=root/'results'/PEAK
    cfg=json.loads((base/'effective-config.json').read_text())
    if cfg!=json.loads((root/'configs'/(PEAK+'.json')).read_text()):raise ValueError('Archived effective config mismatch')
    lock=json.loads((base/'agentx-all-levels-historical/service-lock.json').read_text())
    checked=0;external=[]
    for path,want in lock['snapshot']['sources'].items():
        target=mapped(path,root,task3)
        if Path(path).is_relative_to(TASK3) and not dependencies:
            external.append(path);continue
        if not target.is_file() or digest(target)!=want:raise ValueError('Locked dependency drift '+path)
        checked+=1
    # Runtime-read gate, not a documentation placeholder.
    gate=json.loads((root/'references/materialized-fc1-gate.json').read_text())
    if gate.get('status')!='phase1_GPU_byte_exact_gate_passed' or len(gate.get('cases',[]))!=21:
        raise ValueError('Required FC1 gate missing or changed')
    return {'passed':True,'manifest_files':len(rows),'locked_sources_checked':checked,
            'external_native_sources_deferred':external,'gpu_probed':False,
            'runtime_dependencies_verified':dependencies,'quality_equivalence':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--task3-root',type=Path,default=TASK3);p.add_argument('--dependencies',action='store_true')
    a=p.parse_args();print(json.dumps(verify_archive(a.root,a.task3_root,dependencies=a.dependencies),indent=2))

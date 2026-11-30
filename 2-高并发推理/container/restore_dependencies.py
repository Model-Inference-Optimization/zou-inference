#!/usr/bin/env python3
"""Build only: restore exact archived native files; never rewrite overlay pins."""
import argparse,hashlib,json,os
from pathlib import Path,PurePosixPath
import shutil
ARCHIVE=Path('/home/zoujiarui/aiinfra/task3/container/dependency-sources')
TARGET=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--check',action='store_true');args=parser.parse_args()
    if not args.check and not Path('/.dockerenv').is_file():raise RuntimeError('Dependency restore only runs in the supplied Docker build')
    rows=json.loads(Path(__file__).with_name('dependency-manifest.json').read_text())
    expected={r['path'] for r in rows}
    actual={str(p.relative_to(ARCHIVE)) for p in ARCHIVE.rglob('*') if p.is_file()}
    if actual!=expected:raise RuntimeError('Native source archive membership differs')
    for row in rows:
        rel=PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe native path')
        source=ARCHIVE.joinpath(*rel.parts);target=TARGET.joinpath(*rel.parts)
        if source.is_symlink() or target.is_symlink() or not target.is_file():raise RuntimeError('Expected regular installed source '+str(rel))
        if source.stat().st_size!=row['bytes'] or hashlib.sha256(source.read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Archived native source changed '+str(rel))
        installed=hashlib.sha256(target.read_bytes()).hexdigest()
        if installed not in {row['sha256'],row['stock_sha256']}:raise RuntimeError('Installed native source has unknown provenance '+str(rel))
    changed=[]
    for row in rows:
        source=ARCHIVE/row['path'];target=TARGET/row['path']
        if hashlib.sha256(target.read_bytes()).hexdigest()!=row['sha256']:
            if args.check:raise RuntimeError('Installed native source changed '+row['path'])
            shutil.copyfile(source,target);changed.append(row['path'])
        if hashlib.sha256(target.read_bytes()).hexdigest()!=row['sha256']:raise RuntimeError('Restored native source mismatch')
    print(json.dumps({'archived_native_sources':len(rows),'restored_files':changed,'GPU_initialized':False}))
if __name__=='__main__':main()

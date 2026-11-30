"""CPU-only helpers. Never import torch, vLLM or the archived startup hook."""
from pathlib import Path
import hashlib, json, os, subprocess, sys

VERSIONS={'vllm':'0.32.0','b12x':'1.5.1','flashinfer-python':'0.7.0.post1','triton':'3.7.1','transformers':'5.19.0','tokenizers':'0.23.3','torch':'2.13.0'}
SMALL_MODEL_FILES=('config.json','generation_config.json','tokenizer.json','tokenizer_config.json')
FORBIDDEN=(Path('/home/zoujiarui/aiinfra/.venv'),Path('/home/zoujiarui/aiinfra/task3/runtime/venvs'),Path('/home/zoujiarui/aiinfra/task4/runtime/venvs'))

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def canonical_hash(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def write_new(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,ensure_ascii=False);f.write('\n')
def gpus(value):
    try:ids=[int(x.strip()) for x in value.split(',')]
    except ValueError:raise ValueError('GPU list must contain physical IDs 0,1,2,3')
    if sorted(ids)!=[0,1,2,3] or len(ids)!=4:raise ValueError('This TP4 configuration requires exactly physical GPUs 0,1,2,3')
    return ids

def reject_shared(path):
    p=Path(path).expanduser().absolute()
    if any(q==x or x in q.parents for q in (p,p.resolve()) for x in FORBIDDEN):raise ValueError('Refusing shared historical server environment: '+str(p))
    return p

def metadata(python):
    """Read metadata with -I -S, skipping even venv-local startup hooks."""
    python=reject_shared(python)
    venv=python.parent.parent
    if python.parent.name not in ('bin','Scripts') or not (venv/'pyvenv.cfg').is_file():raise ValueError('--python must explicitly name bin/python in a dedicated venv')
    code="""import importlib.metadata as m,json,sys,sysconfig,re
venv=sys.argv[1]
paths=sysconfig.get_paths(vars={'base':venv,'platbase':venv})
site=paths['purelib']
normalize=lambda s:re.sub('[-_.]+','-',s).lower()
wanted=%r
installed={normalize(d.metadata['Name']):d.version for d in m.distributions(path=[site]) if d.metadata.get('Name')}
versions={n:installed.get(normalize(n)) for n in wanted}
print(json.dumps({'executable':sys.executable,'prefix':venv,'base_prefix':sys.base_prefix,'python':sys.version.split()[0],'site_packages':site,'versions':versions}))
""" % list(VERSIONS)
    env=os.environ.copy()
    for key in ('PYTHONPATH','PYTHONHOME','PYTHONSTARTUP'):env.pop(key,None)
    proc=subprocess.run([str(python),'-I','-S','-B','-c',code,str(venv)],check=True,capture_output=True,text=True,env=env,timeout=30)
    info=json.loads(proc.stdout);reject_shared(info['site_packages']);info['requested_python']=str(python)
    return info

def bundle_paths(value):
    root=Path(value).resolve()
    source=root/'source/task1-agent'
    if not source.is_dir() or not (root/'provenance.json').is_file():raise ValueError('Expected source/task1-agent and provenance.json under bundle root')
    return root,source

def installed_sources(info,provenance):
    """Explicit archived site-packages paths only; no directory scan."""
    site=Path(info['site_packages']);rows=[]
    for e in provenance.get('code_files',[]):
        src=e.get('path','')
        if '/site-packages/' not in src:continue
        relative=src.split('/site-packages/',1)[1];p=site/relative
        if not p.is_file():raise ValueError('Missing installed dependency source: '+relative)
        observed=digest(p);expected=e['sha256']
        rows.append({'relative':relative,'sha256':observed,'expected_archive_sha256':expected,'matches_archive':observed==expected})
    if not rows:raise ValueError('No explicit dependency pins found in provenance')
    return rows

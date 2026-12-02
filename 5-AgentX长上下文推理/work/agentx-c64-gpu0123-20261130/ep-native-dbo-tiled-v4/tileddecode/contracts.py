"""Exact immutable nativeDBO parent and GPU-passed tiledV2 receipt."""
from hashlib import sha256
import json,os
from pathlib import Path
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');RESULTS=W.parents[1]/'results'
PARENT=W/'ep-native-dbo-v5';PACKAGE=W/'ep-native-dbo-tiled-v4';PRIMITIVE=W/'stable-selector-tiled-v2'
PARENT_SHA='45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec'
PRIMITIVE_SHA='6cbb1e0632abcc7d22315728c9365dc6c64b51d18a6ae239fc15d51eb101069c'
KERNEL_SHA='058f12f4465e30acdfa182f29418e36d2d24df7982f36d96c213cb79e43a0c7c'
SELECTORS_SHA='68968e2b1dee2403bc600b79933cee879b2090eb7871052f90278c6c0c983c59'


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise RuntimeError(msg)
def package(root,want):
    mp=root/'manifest.json';require(sha(mp)==want,'Exact completed package '+str(root));out={str(mp):want}
    for rel,h in json.loads(mp.read_text())['files'].items():
        p=root/rel;require(not p.is_symlink()and sha(p)==h,'Package source drift '+str(p));out[str(p)]=h
    return out

def verify(own_sha=None):
    locked=package(PARENT,PARENT_SHA)|package(PRIMITIVE,PRIMITIVE_SHA)
    require(sha(PRIMITIVE/'kernel.py')==KERNEL_SHA,'Exact tiledV2 kernel')
    locked.update(package(PACKAGE,own_sha or os.environ['TASK4_TILED_DECODE_SHA256']))
    return locked


def validate_receipt(data):
    require(data.get('passed')is True and data.get('complete')is True and data.get('formal_eligible')is False and data.get('service_modified')is False,'Actual passed standalone tiledV2 receipt required')
    require(data.get('physical_gpus')==[0]and data.get('sources',{}).get('kernel.py')==KERNEL_SHA,'Actual source/physicalGPU receipt')
    cases=data.get('cases',[]);require(len(cases)==29 and all(x.get('passed')is True for x in cases),'Complete actual29checks')
    normal=[x for x in cases if'width'in x]
    require({(x['width'],x['mode'])for x in normal}=={(w,m)for w in(513,4096,32768,81920)for m in('random','ties','zero','neginf','posinf')},'All actualwidth/mode controls')
    require(all(x.get('exact_parent')and x.get('exact_oracle')and x.get('guards')and x.get('poison')and x.get('repeats')==3 for x in normal),'Actual oracle/guards/poison controls')
    require({x.get('error_control'):x.get('code')for x in cases if'error_control'in x}==dict(nan=2,geometry=1,duplicate=3,missing=3),'Actualerror controls')
    require({(x.get('extent'),x.get('start'))for x in cases if x.get('stale_positive_padding')}=={(0,0),(1,0),(1,17),(511,7)},'V2paddingfix controls')
    require(sum(x.get('nan_and_duplicate_priority')is True for x in cases)==1 and data.get('private_graphs_changed_inputs')is True,'V2errorpriority/privategraph controls')
    require(any(x.get('rows')==192 and x.get('width')==81920 and len(x.get('samples_ms',[]))==5 for x in data.get('timings',[])),'Actual192x81920timingreceipt')
    return True


def receipt(path,want=None):
    p=Path(path);require(p.is_absolute()and not p.is_symlink()and p.resolve().is_relative_to(RESULTS),'Own actual tiledV2 GPU receipt')
    h=sha(p);require(want is None or h==want,'TiledGPUreceipt changed');validate_receipt(json.loads(p.read_text()));return dict(path=str(p),sha256=h,kernel_sha256=KERNEL_SHA)

"""Exercise actual builder -> launch source locks -> identity snapshot without processes/network."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P));import build,verify
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
run='agentx-2000-packetnosplit4567-CPUPATH01'
parent=P.parent/'nosplit/configs/agentx-2000-nosplit4567-20261202-01.json'
cfg=build.build(parent,run,Path('/home/zoujiarui/aiinfra/task4/results/packetnosplit4567-operator-UNRUN/summary.json'))
os.environ['TASK4_PACKET4567_SHA256']=cfg['environment']['TASK4_PACKET4567_SHA256']
locks=verify.verify()
# Add actual immutable cache/source closure exactly as launcher does.
cache=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-performance-cache-v1')
spec=importlib.util.spec_from_file_location('_pathcheck_cache_contracts',cache/'contracts.py');contracts=importlib.util.module_from_spec(spec);spec.loader.exec_module(contracts)
locks.update(contracts.verify(cfg['environment']['TASK4_NATIVE_CACHE_SHA256']))
locks.update(contracts.verify_base(json.loads(cfg['environment']['TASK4_CACHE_BASEPINS'])))
spec=importlib.util.spec_from_file_location('_pathcheck_identity',P/'quality/identity4567.py');identity=importlib.util.module_from_spec(spec);spec.loader.exec_module(identity)
spec=importlib.util.spec_from_file_location('_pathcheck_quality',P/'quality/run_quality.py');quality=importlib.util.module_from_spec(spec)
sys.path.insert(0,str(P/'quality'));spec.loader.exec_module(quality)
assert identity.NEW==quality.NEW==P
virtual=Path('/home/zoujiarui/aiinfra/task4/results')/run
actual=P/'configs/cpu-path-fixture';actual.mkdir(exist_ok=True)
values={'effective-config.json':cfg,'launch.json':dict(id=run,pid=0,start_ticks=0,gpu_ids=[4,5,6,7]),'source-manifest.json':locks}
for name,v in values.items():(actual/name).write_text(json.dumps(v,indent=2))
original_read=Path.read_text;original_bytes=Path.read_bytes
paths={virtual/name:actual/name for name in values}
def mapped_read(path,*a,**kw):return original_read(paths.get(path,path),*a,**kw)
def mapped_bytes(path,*a,**kw):return original_bytes(paths.get(path,path),*a,**kw)
# Only three virtual result artifacts are mapped; actual module files, source pins,
# device transforms, validators and hash reads execute unmodified.
with patch.object(Path,'read_text',mapped_read),patch.object(Path,'read_bytes',mapped_bytes),patch.object(identity,'urlopen',side_effect=AssertionError('HTTP forbidden')),patch.object(identity.subprocess,'check_output',side_effect=AssertionError('Process/GPU probe forbidden')):
 result=identity.snapshot(virtual,live=False)
assert result['run']==run and result['gpu_ids']==[4,5,6,7]and result['config_sha256']==sha(actual/'effective-config.json')
print(json.dumps(dict(passed=True,actual_identity_snapshot=True,live=False,source_files=len(locks),actual_candidate_root=str(P),virtual_results=str(virtual),fixture=str(actual),GPU_used=False,network=False,process_called=False)))

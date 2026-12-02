"""Focused source-composition tests, no CUDA/vLLM imports."""
import ast,copy,hashlib,importlib.machinery,json,os,sys,types
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent;N=P.parent;PV=N.parent/'agentx-c64-gpu0123-20261130/ep-native-pv-v1'
sys.path.insert(0,str(PV));from pvchild import contracts,runtime
assert contracts.receipt()['cases']==12
raw=json.loads(contracts.GATE.read_text());manifest=json.loads((contracts.PATCH/'manifest.json').read_text())
for kind in ('missing','byte','history','graph','source'):
 v=copy.deepcopy(raw)
 if kind=='missing':v['cases'].pop()
 if kind=='byte':v['cases'][0]['checks'][0]['output_bytes_equal']=False
 if kind=='history':v['cases'][0]['history1_KV_isolation']=False
 if kind=='graph':v['cases'][0]['checks'][-1]['reference_graph_vs_fresh_eager']=False
 if kind=='source':v['modules']['candidate_name']='bad'
 try:contracts.validate_receipt(v,manifest);raise AssertionError('Weak PV gate accepted')
 except RuntimeError:pass
# Actual new worker ordering and finally restoration, using exact original runtime object.
calls=[]
class Parent:
 def init_worker_extension(self):calls.append(('parent',self.vllm_config.parallel_config.worker_extension_cls))
ns={'__name__':'pv4567.test_worker'}
with patch.dict(sys.modules,{'raggedoff.worker':types.SimpleNamespace(PrefillNoRaggedWorker=Parent)}):exec(compile((P/'pv4567/worker.py').read_text(),'actual-pv4567-worker','exec'),ns)
ns['print']=lambda *a,**k:None
obj=ns['NativePVNoSplitWorker']();obj.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(worker_extension_cls='pv4567.worker.NativePVNoSplitWorker'))
with patch.object(runtime,'install',side_effect=lambda w:calls.append('pv')or {}),patch.object(runtime,'status',return_value={}),patch.dict(os.environ,TASK4_NO_SPLIT='1'):
 obj.init_worker_extension()
 assert calls==['pv',('parent','raggedoff.worker.PrefillNoRaggedWorker')]
 assert obj.vllm_config.parallel_config.worker_extension_cls=='pv4567.worker.NativePVNoSplitWorker'
 with patch.object(Parent,'init_worker_extension',side_effect=ValueError('fault')):
  try:obj.init_worker_extension();raise AssertionError('Fault swallowed')
  except ValueError:pass
 assert obj.vllm_config.parallel_config.worker_extension_cls=='pv4567.worker.NativePVNoSplitWorker'
# Original runtime status must reject unloaded module or changed factory.
old=lambda:None;serving=types.SimpleNamespace(status=lambda:dict(active=True,module_loaded=True,module_name=contracts.MODULE,gate_sha256=contracts.GATE_SHA,stats=dict(factory_calls=1)))
mla=types.SimpleNamespace(gen_sparse_mla_sm120_module=old);exe=types.SimpleNamespace(gen_sparse_mla_sm120_module=old)
saved=runtime._STATE;runtime._STATE=dict(serving=serving,mla=mla,execution=exe,factory=old,rank=3,generation='generation')
try:
 assert runtime.status()['qualification_status_ok']
 mla.gen_sparse_mla_sm120_module=lambda:None;assert not runtime.status()['qualification_status_ok']
 mla.gen_sparse_mla_sm120_module=old;serving.status=lambda:dict(active=True,module_loaded=False,module_name=contracts.MODULE,gate_sha256=contracts.GATE_SHA,stats=dict(factory_calls=0));assert not runtime.status()['qualification_status_ok']
finally:runtime._STATE=saved
sys.path.insert(0,str(P));import build
parent=N/'nosplit/configs/agentx-2000-nosplit4567-20261202-01.json';c=build.build(parent,'agentx-2000-pvnosplit4567-prepared01');p=json.loads(parent.read_text())
for option in ('--max-model-len','--max-num-seqs','--max-num-batched-tokens','--speculative-config','--compilation-config','--scheduler-cls','--prefill-schedule-interval'):
 assert c['argv'][c['argv'].index(option)+1]==p['argv'][p['argv'].index(option)+1],option
assert c['environment']['TASK4_NATIVE_PV_SHA256']==contracts.sha(PV/'manifest.json')and c['environment']['TASK4_NATIVE_PV_SHA256']!=c['environment']['TASK4_PV4567_SHA256']
assert c['environment']['TASK4_NO_SPLIT']=='1'and not c['pv4567']['packet']and not c['pv4567']['ragged']
os.environ['TASK4_PV4567_SHA256']=hashlib.sha256((P/'manifest.json').read_bytes()).hexdigest();os.environ['TASK4_NATIVE_PV_SHA256']=contracts.sha(PV/'manifest.json');import verify;locks=verify.verify()
for path in P.rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
entry=(P/'entry.py').read_text();assert entry.index('no_split.install()')<entry.index('from vllm.entrypoints.cli.main')
for name in ('torch','vllm','cuda','triton','cutlass'):assert name not in sys.modules
print(json.dumps(dict(passed=True,GPU_used=False,network=False,locked_sources=len(locks),tests=['original12case-rejections','63candidate81upstream-source-locks','actual-newworker-PV-before-parent-once','actual-newworker-failure-finally-restores','actual-original-runtime-loaded-factory-integrity','exact-parent-core-knobs','distinct-old-and-new-manifests','original-executed-device-worker-guards','nosplit-beforeCLI','AST-noCUDAimports'])))

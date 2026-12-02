"""Exact nativeDBOv5 and original native-PV loader/source/GPU evidence."""
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path

W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
RESULTS=W.parents[1]/'results';PARENT=W/'ep-native-dbo-v5';PACKAGE=W/'ep-native-pv-v1'
PATCH=W.parents[1]/'runtime/patches/task4_attention_second'
SITE=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/flashinfer')
GATE=RESULTS/'attention-native-load-screen-20261121T080326Z/gate.json'
WORKER='pvchild.worker.NativePVWorker'
PARENT_SHA='45924be96f6aa87567ea1c93ec65f0a0928d2f5dbbdfc3265816a7cb61ee97ec'
GATE_SHA='655809cb7c975629c1e9a65423a4be8807f10dfbbaac69f56b38838719d9c677'
MODULE='task4_sparse_mla_sm120_native_PV_B_13d14c710354cb79'
PINS={PATCH/'manifest.json':'1246d9a1138f10295118ffae8a6246de6cf45774bc7b8e5932556b77c85d9032',
 PATCH/'integration.py':'df12f9c4daad469e0477532d224fda38ec9cec2ad701d111901cc08e6a26c744',
 PATCH/'serving.py':'db39f20e6472c00300e683073e64db7ccf7878c08f6993198a5f1223ab79eab6',
 SITE/'jit/mla.py':'df24a68d4887d0979a3b84942f7a55644a5a467a3f078b5abc43a46194339e4b',
 SITE/'mla/_sparse_mla_sm120/_execution.py':'2844c039c4efea9e847282f50e3fc45e366463314593e2525e7eb3f5a0d56512'}

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise RuntimeError(msg)
def load(name,path):
 sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def package(root,want):
 mp=root/'manifest.json';require(sha(mp)==want,'Exact source package '+str(root));out={str(mp):want}
 for rel,h in json.loads(mp.read_text())['files'].items():
  p=root/rel;require(not p.is_symlink()and sha(p)==h,'Package source drift '+str(p));out[str(p)]=h
 return out

def validate_receipt(g,m):
 require(g.get('passed')is True and g.get('status')=='GPU_gate_passed'and g.get('GPU_launched')is True,'Actual original nativePV GPU gate')
 require(g.get('physical_gpu')=='4','Historical original gate identity; no current GPU4 use')
 require(g['modules']['candidate_name']==MODULE==m['module_name']and g['modules']['candidate_sha256']==m['candidate_sha256']and g['modules']['upstream_sha256']==m['upstream_sha256'],'Exact original module/source equality')
 modes=('c4_fulltile','c128_masked');suffixes=('long-r64','long-r129','long-r1024','long-r4288','boundaries','no-sink')
 cases=g.get('cases',[]);require(len(cases)==12 and {x['case']['id']for x in cases}=={a+'-'+b for a in modes for b in suffixes},'Exact original12 cases')
 stages={'eager','history0_q_changed','history0_KV_replaced','graph_replay_changed_inputs_0','graph_replay_changed_inputs_1','graph_replay_changed_inputs_2'}
 for case in cases:
  require(case.get('passed')is True and case.get('inputs_shared_between_modules')is True and case.get('history1_unchanged')is True and case.get('history1_KV_isolation')is True,'Original case/history isolation')
  checks=case['checks'];require(len(checks)==6 and {x['stage']for x in checks}==stages,'Full original changed-input checks')
  for c in checks:
   require(all(c.get(k)is True for k in('passed','output_bytes_equal','lse_bytes_equal','guards','finite_output','lse_has_no_nan','first_empty_row_zero'))and c.get('max_abs')==0.,'Unchanged output/LSE byte equality and guards')
   if c['stage'].startswith('graph_'):require(c.get('reference_graph_vs_fresh_eager')is True,'Graph vs fresh eager reference')
 return True

def receipt(path=GATE,want=GATE_SHA):
 p=Path(path);require(p==GATE and not p.is_symlink()and sha(p)==want==GATE_SHA,'Exact immutable nativePV receipt')
 g=json.loads(p.read_text());m=json.loads((PATCH/'manifest.json').read_text());validate_receipt(g,m)
 return dict(path=str(p),sha256=GATE_SHA,module_name=MODULE,cases=12)

def verify(own=None):
 locked=package(PARENT,PARENT_SHA)|package(PACKAGE,own or os.environ['TASK4_NATIVE_PV_SHA256'])
 locked.update(load('_pv_native_contracts',PARENT/'nativedbo/contracts.py').verify(PARENT_SHA))
 for path,want in PINS.items():require(not path.is_symlink()and sha(path)==want,'Exact nativePV factory/loader source '+str(path));locked[str(path)]=want
 manifest=json.loads((PATCH/'manifest.json').read_text())
 for root,key in((PATCH,'candidate_sha256'),(SITE,'upstream_sha256')):
  for rel,want in manifest[key].items():
   path=root/rel;require(not path.is_symlink()and sha(path)==want,'NativePV source drift '+str(path));locked[str(path)]=want
 gate=receipt();locked[gate['path']]=gate['sha256'];return locked

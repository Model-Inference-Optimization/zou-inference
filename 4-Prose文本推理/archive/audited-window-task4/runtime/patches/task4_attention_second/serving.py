"""Fresh-worker serving overlay; requires exact GPU evidence. No automatic activation."""
from pathlib import Path
import hashlib,json,os,sys
from .integration import verify_sources,make_factory
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
_STATE=None
def install():
 global _STATE
 if _STATE is not None:return _STATE
 if os.environ.get("TASK4_ATTENTION_NATIVE_LOAD")!="1":raise RuntimeError("Explicit attention opt-in required")
 m=verify_sources()
 gate=Path(os.environ["TASK4_ATTENTION_NATIVE_GATE"]).resolve()
 if not gate.is_relative_to(TASK4/"results"):raise RuntimeError("Evidence outside task4")
 evidence=json.loads(gate.read_text())
 if not evidence.get("passed") or evidence.get("status")!="GPU_gate_passed" or len(evidence.get("cases",[]))!=12:raise RuntimeError("Complete GPU gate required")
 if evidence["modules"]["candidate_name"]!=m["module_name"] or evidence["modules"]["candidate_sha256"]!=m["candidate_sha256"]:raise RuntimeError("Stale GPU candidate identity")
 from flashinfer.jit import mla as jit_mla
 from flashinfer.mla._sparse_mla_sm120 import _execution
 if _execution.get_sparse_mla_sm120_module.cache_info().currsize:raise RuntimeError("Attention module already loaded")
 old=jit_mla.gen_sparse_mla_sm120_module
 new=make_factory(old,m)
 stats={"factory_calls":0}
 def observed():
  stats["factory_calls"]+=1
  return new()
 changed=[]
 for name,module in tuple(sys.modules.items()):
  if name.startswith("flashinfer") and getattr(module,"gen_sparse_mla_sm120_module",None) is old:
   module.gen_sparse_mla_sm120_module=observed;changed.append(name)
 if _execution.gen_sparse_mla_sm120_module is not observed:raise RuntimeError("Execution factory not replaced")
 _STATE={"active":True,"module_name":m["module_name"],"factory_modules":changed,"candidate_sha256":m["candidate_sha256"],"gate":str(gate),"gate_sha256":hashlib.sha256(gate.read_bytes()).hexdigest(),"stats":stats,"generation":os.environ.get("TASK4_LAUNCH_GENERATION"),"model_correctness":"pending","end_to_end_gain":None}
 return _STATE
def status():
 from flashinfer.mla._sparse_mla_sm120 import _execution
 return {**(_STATE or {"active":False}),"module_loaded":bool(_execution.get_sparse_mla_sm120_module.cache_info().currsize)}

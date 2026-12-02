"""CPU import/composition gate for actual scheduler/extension classes; no CUDA."""
from pathlib import Path
from types import ModuleType,SimpleNamespace as S
from collections import Counter
from unittest.mock import patch
import ast,json,sys,os,hashlib,copy
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from k3_context_profile import profile
profile.install_profile_bindings()
from balanced_k4_20261115 import overlay
# Execute real native schedule from pinned source, sufficient for class compilation.
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
tree=ast.parse((V/"v1/core/sched/scheduler.py").read_text())
node=next(n for n in next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Scheduler").body
          if isinstance(n,ast.FunctionDef) and n.name=="schedule")
ns={}
exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),node],type_ignores=[])),"<native-schedule>","exec"),ns)
class NativeScheduler:
 schedule=ns["schedule"]
class NativeAsyncScheduler(NativeScheduler):
 pass
modules={}
for name in ["vllm","vllm.v1","vllm.v1.core","vllm.v1.core.sched","vllm.v1.core.sched.scheduler","vllm.v1.core.sched.async_scheduler"]:
 modules[name]=ModuleType(name)
modules["vllm.v1.core.sched.scheduler"].Scheduler=NativeScheduler
modules["vllm.v1.core.sched.async_scheduler"].AsyncScheduler=NativeAsyncScheduler
with patch.dict(sys.modules,modules):
 from k3_context_profile.scheduler import K3ContextScheduler
 from balanced_k4_20261115 import base_scheduler
 assert base_scheduler.eligible is overlay.eligible
 assert issubclass(K3ContextScheduler,NativeAsyncScheduler)
 assert K3ContextScheduler.schedule is not NativeScheduler.schedule
 # The actual compiled q4 schedule source explicitly uses the q4 fixture transform.
 assert "balanced_cohort_20261115" in K3ContextScheduler.schedule.__code__.co_filename
 # Imported parent coordinator was changed by the original cohort_window binding.
 from cohort_window.coordinator import ExtendedCohortCoordinator
 assert base_scheduler.SharedCoordinator is ExtendedCohortCoordinator
# Actual extension class body calls profile before real parent's hook.
calls=[]
mod=ModuleType("balanced_k4_packet_20261115.extension")
class Parent:
 def init_worker_extension(self):
  from balanced_k4_20261115 import overlay,ragged_overlay,ragged_policy
  assert getattr(overlay.eligible,"_syn_k3_profile")==profile.PROFILE
  assert ragged_overlay.plan is ragged_policy.plan
  calls.append("parent_after_profile")
mod.BalancedK4PacketWorkerExtension=Parent
with patch.dict(sys.modules,{"balanced_k4_packet_20261115.extension":mod}):
 from k3_context_profile.extension import K3ContextWorkerExtension
 obj=K3ContextWorkerExtension();obj.init_worker_extension()
 assert calls==["parent_after_profile"] and obj.syn_k3_context_status()["target_query_bound"]==4
# Counted adaptation fail closed: impossible anchor cannot mutate the function.
old=overlay.eligible
try:profile.compile_exact(overlay,"eligible",[("not-a-real-anchor","changed",1)])
except RuntimeError:pass
else:raise AssertionError("drift accepted")
assert overlay.eligible is old
result=dict(passed=True,CPU_only=True,actual_scheduler_module_import=True,
 actual_extension_body_executed=True,scheduler_inherits_native_async=True,
 scheduler_q4_compiled_body=True,imported_by_value_eligible_identity=True,
 selected30s_coordinator_identity=True,parent_installed_after_K3_binding=True,
 exact_anchor_drift_rejected=True,GPU_qualified=False,
 source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob("*.py")})
with (HERE/"initialization-cpu-evidence.json").open("x") as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))

import ast,contextlib,hashlib,io,json,os,pathlib,sys,types
from unittest.mock import patch
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");p=pathlib.Path(__file__).parent;events=[];checks={}
parent=types.ModuleType("task4_operator_next.extension")
class Parent:
 def init_worker_extension(self):events.append("retained_parent")
parent.OperatorWorkerExtension=Parent
nextmod=types.ModuleType("task4_qnorm_inplace_next.integration")
def install():events.append("constant_n_install");return dict(active=True)
nextmod.install=install;nextmod.status=lambda:dict(active=True,calls=7)
with patch.dict(sys.modules,{parent.__name__:parent,nextmod.__name__:nextmod}),patch.dict(os.environ,{"TASK4_QNORM_CONSTANT_N":"1"}),contextlib.redirect_stderr(io.StringIO()):
 ns={"__name__":"inert_constant_entry"};exec(compile((p/"extension.py").read_text(),str(p/"extension.py"),"exec"),ns);cls=ns["ConstantNQnormWorkerExtension"];w=cls();w.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(data_parallel_rank=1));w.init_worker_extension();checks["parent_then_exact_next_install"]=events==["retained_parent","constant_n_install"];checks["status_RPC_uses_next"]=w.task4_qnorm_inplace_status()["calls"]==7
 events.clear()
 with patch.dict(os.environ,{"TASK4_QNORM_CONSTANT_N":"0"}):
  try:w.init_worker_extension();checks["missing_optin_rejected_before_parent"]=False
  except RuntimeError:checks["missing_optin_rejected_before_parent"]=not events
 code=(p/"extension.py").read_text();checks["no_old_worker_or_integration"]=not any(x in code for x in ["task4_qnorm_inplace_20261121","QnormInplaceWorkerExtension"])
 ns={"__name__":"gate_plan_test","__file__":str(p/"gate.py")};exec(compile((p/"gate.py").read_text(),str(p/"gate.py"),"exec"),ns);plan=ns["plan"]();checks["plan_all_shapes"]=plan["shapes"]==[0,1,17,128,160,1137,4220,4288,8056,8192,8576];checks["plan_no_GPU_imports"]="torch" not in sys.modules and "triton" not in sys.modules
checks["all_passed"]=all(checks.values());assert checks["all_passed"],checks
result=dict(passed=True,checks=checks,plan=plan,GPU_executed=False)
path=pathlib.Path(sys.argv[1]);path.write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))

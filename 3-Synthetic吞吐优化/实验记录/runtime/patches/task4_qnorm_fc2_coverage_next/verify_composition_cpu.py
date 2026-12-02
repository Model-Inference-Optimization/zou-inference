"""Execute actual extension methods with inert installers; zero CUDA imports."""
import contextlib,io,json,os,pathlib,sys,types
from unittest.mock import patch
ROOT=pathlib.Path("/home/zoujiarui/aiinfra/task4");events=[];checks={}
def module(name,**attrs):
 m=types.ModuleType(name);m.__dict__.update(attrs);return m
def install(name):
 def action(*args):events.append(name);return dict(active=True,stats={},calls=0)
 return action
class Parent:
 def init_worker_extension(self):events.append("cap_and_retained_parent")
 def task3_execution_pipeline_status(self):return {}
fixtures={
 "task4_indexer_cap_worker.extension":module("task4_indexer_cap_worker.extension",IndexerCallCapWorkerExtension=Parent),
 "task4_attention_second.serving":module("task4_attention_second.serving",install=install("attention")),
 "task4_indexer_ragged.integration":module("task4_indexer_ragged.integration",install=install("ragged")),
 "task4_fc1_schedule.integration":module("task4_fc1_schedule.integration",install=install("fc1")),
 "task4_fc2_serving_next.integration":module("task4_fc2_serving_next.integration",install=install("fc2_next")),
 "task4_packet_vector.integration":module("task4_packet_vector.integration",install=install("packet_vector")),
 "task4_qnorm_inplace_20261121.integration":module("task4_qnorm_inplace_20261121.integration",install=install("qnorm_inplace"),status=lambda:dict(active=True,calls=123)),
}
flags=dict(TASK4_FC2_SERVING_NEXT="1",TASK4_FC2_METADATA="1",TASK4_ATTENTION_NATIVE_LOAD="1",TASK4_INDEXER_RAGGED="1",TASK4_PACKET_VECTOR="1",TASK4_QNORM_FC2_COVERAGE_NEXT="1",TASK4_ATTENTION_PARALLEL_FOOTER="0")
source=ROOT/"runtime/patches/task4_fc2_serving_next/extension.py";next_source=pathlib.Path(__file__).with_name("extension.py")
with patch.dict(sys.modules,fixtures),patch.dict(os.environ,flags),contextlib.redirect_stderr(io.StringIO()):
 parent_module=module("task4_fc2_serving_next.extension");exec(compile(source.read_text(),str(source),"exec"),parent_module.__dict__)
 with patch.dict(sys.modules,{"task4_fc2_serving_next.extension":parent_module}):
  local=module("task4_qnorm_fc2_coverage_next.extension");exec(compile(next_source.read_text(),str(next_source),"exec"),local.__dict__)
  cls=local.QnormFC2CoverageWorkerExtension;worker=cls();worker.vllm_config=types.SimpleNamespace(parallel_config=types.SimpleNamespace(data_parallel_rank=2))
  worker.init_worker_extension();checks["actual_hook_order"]=events==["attention","cap_and_retained_parent","ragged","fc1","fc2_next","packet_vector","qnorm_inplace"]
  checks["qnorm_installed_once"]=events.count("qnorm_inplace")==1;checks["only_next_fc2"]=events.count("fc2_next")==1 and "fc2_old" not in events
  state=worker.task4_qnorm_inplace_status();checks["qnorm_rpc_retained"]=state["active"] and state["calls"]==123 and state["data_parallel_rank"]==2
  checks["retained_fc2_status_inherited"]=worker.task4_fc2_metadata_status.__func__ is parent_module.FC2CoverageWorkerExtension.task4_fc2_metadata_status
  events.clear()
  with patch.dict(os.environ,{"TASK4_QNORM_FC2_COVERAGE_NEXT":"0"}):
   try:worker.init_worker_extension();checks["missing_optin_rejected_before_hooks"]=False
   except RuntimeError:checks["missing_optin_rejected_before_hooks"]=not events
  for key in ["TASK4_FC2_SERVING_NEXT","TASK4_FC2_METADATA","TASK4_INDEXER_RAGGED"]:
   events.clear()
   with patch.dict(os.environ,{key:"0"}):
    try:worker.init_worker_extension();checks[key+"_guard"]=False
    except RuntimeError:checks[key+"_guard"]="qnorm_inplace" not in events
checks["no_torch_import"]= "torch" not in sys.modules
assert all(checks.values()),checks
result=dict(passed=True,checks=checks,CUDA_imported=False,GPU_qualified=False,model_qualified=False,formal_performance_claim=None)
path=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else None
if path:path.write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

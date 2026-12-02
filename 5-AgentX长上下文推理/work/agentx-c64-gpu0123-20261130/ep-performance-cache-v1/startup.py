"""Original router only, before clients; no old runtime or TASK3 bootstrap."""
import json,os,sys
from pathlib import Path
from contracts import T,require
_INSTALLED=False
def install():
 global _INSTALLED
 require(not _INSTALLED,'No duplicate explicit router startup')
 require(not any(k.startswith('TASK3_')for k in os.environ),'Do not restore legacy model/atomic environment')
 require(os.environ.get('TASK4_NATIVE_CACHE')=='1'and os.environ.get('TASK4_WORKLOAD_ROUTER')=='1'and os.environ.get('TASK4_PREFIX_AFFINITY')=='0','Explicit corrected cache/router child only')
 run=os.environ['TASK4_LAUNCH_GENERATION'];root=Path(os.environ['TASK4_WORKLOAD_SNAPSHOT_ROOT'])
 require(root==T/'results'/run/'workload-snapshots','Exact original snapshot root')
 require(os.environ['TASK4_WORKLOAD_GENERATION']==run and os.environ['TASK4_WORKLOAD_SNAPSHOT_DIR']==str(root/run),'Exact original reader/writer generation')
 # This original install only wraps DPLBAsyncMPClient. It never installs MoE,
 # attention, communication, config or worker methods.
 from task4_workload_router import routing
 routing.install()
 from task4_agentx_recompute_cost import RecomputeCostRouter,PARENT,PARENT_SHA
 import task4_agentx_recompute_cost as cost
 from contracts import sha
 from vllm.v1.engine.core_client import DPLBAsyncMPClient
 wrapper=DPLBAsyncMPClient.get_core_engine_for_request
 require(not cost._INSTALLED and routing.WorkloadRouter is PARENT and sha(Path(routing.__file__))==PARENT_SHA,'Exact original late-context router class')
 require(getattr(wrapper,'_task4_workload',False)and wrapper.__globals__ is routing.__dict__,'Actual original wrapper installed before any clients')
 # Select the exact original subclass only. Do not call the old installer with
 # a fictitious original_bootstrap_complete marker: no old bootstrap ran here.
 routing.WorkloadRouter=RecomputeCostRouter;cost._INSTALLED=True
 require(DPLBAsyncMPClient.get_core_engine_for_request is wrapper,'No second native route wrapper')
 require(not any(n in sys.modules for n in('fusion_entry','task3_fusion_impl','task3_fp8_impl','task3_agrs_fp8_entry','packed_fp8_transport_research.fused.worker_bootstrap','task4_workload_entry')),'Legacy model bootstrap must stay absent')
 _INSTALLED=True
 print('[native-cache-startup] '+json.dumps(dict(active=True,generation=run,router_class=routing.WorkloadRouter.__name__,original_wrapper_reused=True,legacy_bootstrap_run=False,model_providers_changed=False)),flush=True)

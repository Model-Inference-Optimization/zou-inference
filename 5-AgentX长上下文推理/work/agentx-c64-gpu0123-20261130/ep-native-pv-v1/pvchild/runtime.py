"""Reuse original verified loader; retain exact observed native factory objects."""
import os
from pathlib import Path
from .contracts import PATCH,SITE,MODULE,GATE,GATE_SHA,verify,require
_STATE=None

def install(worker):
 global _STATE
 require(_STATE is None and os.environ.get('TASK4_NATIVE_PV')=='1','Fresh explicit nativePV child')
 verify();r=worker.model_runner
 require(getattr(r,'model',None)is None and getattr(r,'cudagraph_manager',None)is None,'NativePV before model/profile/graphs')
 require(os.environ.get('TASK4_ATTENTION_NATIVE_LOAD')=='1'and os.environ.get('TASK4_ATTENTION_NATIVE_GATE')==str(GATE),'Exact nativePV explicit original gate')
 from task4_attention_second import serving
 from flashinfer.jit import mla
 from flashinfer.mla._sparse_mla_sm120 import _execution
 require(Path(serving.__file__).resolve()==PATCH/'serving.py'and Path(mla.__file__).resolve()==SITE/'jit/mla.py'and Path(_execution.__file__).resolve()==SITE/'mla/_sparse_mla_sm120/_execution.py','Actual nativePV namespace origins')
 require(serving._STATE is None,'Do not reuse another loader state')
 before=mla.gen_sparse_mla_sm120_module
 value=serving.install()
 observed=mla.gen_sparse_mla_sm120_module
 require(observed is _execution.gen_sparse_mla_sm120_module and observed is not before,'Exact shared changed attention factory')
 require(value['module_name']==MODULE and value['gate_sha256']==GATE_SHA,'Exact original passed PV module')
 _STATE=dict(serving=serving,mla=mla,execution=_execution,factory=observed,
   rank=worker.vllm_config.parallel_config.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'])
 return status()

def status():
 if _STATE is None:return dict(active=False)
 s=_STATE;value=dict(s['serving'].status())
 intact=s['mla'].gen_sparse_mla_sm120_module is s['factory']and s['execution'].gen_sparse_mla_sm120_module is s['factory']
 value.update(rank=s['rank'],generation=s['generation'],factory_identity_intact=intact,
   factory_function_id=id(s['factory']),native_factory_sources_pinned=True,formal_eligible=False)
 value['qualification_status_ok']=bool(value.get('active')and value.get('module_loaded')and intact and value['stats']['factory_calls']>0 and value.get('module_name')==MODULE and value.get('gate_sha256')==GATE_SHA)
 return value

"""CPU CLI/class construction gate; cannot initialize CUDA or load a model."""
import os,json,sys,copy
from pathlib import Path
from unittest.mock import patch
import torch
assert not torch.cuda.is_initialized()
def no_cuda(*a,**k):raise RuntimeError('CUDA initialization prohibited during CPU validation')
torch.cuda._lazy_init=no_cuda
from vllm.entrypoints.cli.serve import make_arg_parser
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.engine.arg_utils import AsyncEngineArgs
from c64_pp_stagger_v2.scheduler import StaggeredAsyncScheduler,ObservedAsyncScheduler,AsyncScheduler
ROOT=Path(__file__).resolve().parents[3]
reports=[]
for label,cls in [('observe',ObservedAsyncScheduler),('stagger',StaggeredAsyncScheduler)]:
 run='pp4-k4-'+label+'-001';c=json.loads((ROOT/'configs'/(run+'.json')).read_text());os.environ['C64_PP_RUN']=run
 parser=make_arg_parser(FlexibleArgumentParser());args=parser.parse_args(c['argv'][3:]);args.model=args.model_tag
 config=AsyncEngineArgs.from_cli_args(args).create_engine_config()
 assert config.scheduler_config.get_scheduler_cls() is cls
 assert config.max_concurrent_batches==5
 def cpu_parent_init(self,*a,**kw):
  self.vllm_config=config;self.max_num_scheduled_tokens=config.scheduler_config.max_num_scheduled_tokens;self.decode_stagger=4
 with patch.object(AsyncScheduler,'__init__',cpu_parent_init):
  obj=cls();assert obj._pp_decode_cap==(16 if label=='stagger' else None)
  # Flush uses exact candidate path only; no model/tensor data present.
  assert obj._pp_summary.path==ROOT/'results'/run/'scheduler-summary.json'
 # Actualscopeguardnegatives, with originalconfiguration restored aftereach.
 rejects=0
 for group,key,bad in [('parallel_config','pipeline_parallel_size',2),('parallel_config','data_parallel_size',2),('parallel_config','tensor_parallel_size',2),('parallel_config','enable_expert_parallel',True),('scheduler_config','max_num_seqs',32),('scheduler_config','max_num_batched_tokens',80),('scheduler_config','async_scheduling',False),('speculative_config','num_speculative_tokens',3),('model_config','max_model_len',8192)]:
  target=getattr(config,group);old=getattr(target,key);setattr(target,key,bad)
  try:
   with patch.object(AsyncScheduler,'__init__',cpu_parent_init):cls()
  except ValueError:rejects+=1
  else:raise AssertionError('Unsupportedscopeaccepted '+group+'.'+key)
  finally:setattr(target,key,old)
 assert rejects==9
 # Prepare-time fake scheduler summary must not block actual first engine init.
 obj._pp_summary.path.rename(obj._pp_summary.path.with_name('cpu-summary-fixture.json'))
 reports.append({'run':run,'scheduler_class':str(cls),'cap':obj._pp_decode_cap,'CLI_parsed':True,'config_created':True,'scope_ctor_executed':True,'scope_negatives':rejects,'capacity_unchanged':config.scheduler_config.max_num_batched_tokens==8576 and config.scheduler_config.max_num_seqs==64,'CUDA_initialized':torch.cuda.is_initialized()})
assert not torch.cuda.is_initialized()
print(json.dumps({'passed':True,'model_loaded':False,'records':reports},indent=2))

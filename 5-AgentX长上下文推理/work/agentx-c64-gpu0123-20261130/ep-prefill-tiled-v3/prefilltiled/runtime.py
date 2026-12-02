"""Exact prefill repair callback; flat count arena gives contiguous actual tiles."""
from functools import wraps
import ast,importlib.util,os,types
from pathlib import Path
from types import FunctionType
from .contracts import BASE,PRIMITIVE,TILED,PACKAGE,KERNEL_SHA,verify,composition_receipt,sha,require
_STATE=None
MAX_ROWS=8576;MAX_WIDTH=65536;MAX_TILES=64;SLOTS=8;GUARD=1024
OLD="value=native_prefill(logits,starts,ends,output,rows,stride0,stride1,topk);repair('prefill',logits,starts,ends,output);return value"
NEW="value=native_prefill(logits,starts,ends,output,rows,stride0,stride1,topk);_tiled_prefill_repair(logits,starts,ends,output);return value"

def code_key(code):
 return(code.co_code,code.co_names,code.co_varnames,code.co_freevars,code.co_cellvars,tuple(code_key(x)if isinstance(x,types.CodeType)else x for x in code.co_consts))
def install_ast(raw,decode_old,decode_new,with_prefill):
 require(raw.count(decode_old)==1,'Exact existing decode repair anchor');decoded=raw.replace(decode_old,decode_new,1)
 require(decoded.replace(decode_new,decode_old,1)==raw,'Reversible existing decode substitution')
 changed=decoded
 if with_prefill:
  require(decoded.count(OLD)==1,'Exact one prefill repair anchor');changed=decoded.replace(OLD,NEW,1)
  require(changed.replace(NEW,OLD,1)==decoded,'One reversible prefill repair substitution')
 tree=ast.parse(changed);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='install');future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
 return ast.fix_missing_locations(ast.Module(body=[future,node],type_ignores=[]))
def guarded(torch,shape,dtype,device):
 size=1
 for x in shape:size*=x
 data=torch.full((size+2*GUARD,),-17171,dtype=dtype,device=device);return data,data[GUARD:-GUARD].view(shape)
def allocate_state(torch,device,max_rows=MAX_ROWS):
 allocations=[];slots=[]
 for index in range(SLOTS):
  values=[]
  for shape,dtype in[((max_rows,),torch.float32),((max_rows,4),torch.int32),((max_rows*MAX_TILES*3,),torch.int32),((max_rows,512),torch.int32),((max_rows,4),torch.int32)]:
   data,value=guarded(torch,shape,dtype,device);allocations.append(data);values.append(value)
  slots.append(dict(cutoff=values[0],meta=values[1],count_arena=values[2],temp=values[3],status=values[4]))
 return dict(allocations=allocations,slots=slots,sticky=torch.zeros((SLOTS,4),dtype=torch.int64,device=device),streams={},failures=[],max_rows=max_rows)
def views(slot,rows,width):
 tiles=(width+1023)//1024
 return(slot['cutoff'][:rows],slot['meta'][:rows],slot['count_arena'][:rows*tiles*3].view(rows,tiles,3),slot['temp'][:rows]),slot['status'][:rows]
def make_repair(state,kernel,torch,triton,aggregate,parent_buffers=None):
 slots=state['slots'];streams=state['streams'];sticky=state['sticky'];failures=state['failures']
 def repair(logits,starts,ends,output):
  try:
   rows,width=logits.shape
   require(0<=rows<=state['max_rows']and 1<=width<=MAX_WIDTH,'Bounded actual prefill geometry')
   stream=int(torch.cuda.current_stream(logits.device).cuda_stream)
   if stream not in streams:require(len(streams)<SLOTS,'Atmost8 private prefill scoring streams');streams[stream]=len(streams)
   index=streams[stream];buffers,status=views(slots[index],rows,width)
   result=kernel.repair(logits,starts,ends,output,status,buffers)
   if rows:
    aggregate[(1,)](status,sticky[index],rows,triton.next_power_of_2(rows),num_warps=8)
    if parent_buffers is not None:
     b=parent_buffers()
     if stream not in b['streams']:require(len(b['streams'])<SLOTS,'Atmost8 original prefill streams');b['streams'][stream]=len(b['streams'])
     aggregate[(1,)](status,b['sticky'][b['streams'][stream]],rows,triton.next_power_of_2(rows),num_warps=8)
   return result
  except BaseException as error:failures.append(type(error).__name__+': '+str(error));raise
 return repair

def install_after_decode(worker):
 global _STATE
 require(_STATE is None and os.environ.get('TASK4_PREFILL_TILED')=='1','Fresh explicit prefill tiled child')
 verify();gate=composition_receipt(os.environ['TASK4_PREFILL_TILED_GATE'],os.environ['TASK4_PREFILL_TILED_GATE_SHA256'])
 from nativedbo import selectors
 from tileddecode import runtime as decode
 require(selectors._STATE is None and decode._STATE is not None,'Decode installed before prefill before parent selectors')
 import torch
 from vllm.triton_utils import triton
 from nativedbo.status_kernel import aggregate
 r=worker.model_runner;require(getattr(r,'model',None)is None and getattr(r,'cudagraph_manager',None)is None,'Before model/profile/graphs')
 original=selectors.install;require(original.__globals__ is vars(selectors)and not original.__closure__,'Exact installed selector global state')
 raw=Path(selectors.__file__).read_text();scope=dict(vars(selectors));exec(compile(install_ast(raw,decode.OLD,decode.NEW,False),'expected_decode_installer','exec'),scope)
 require(code_key(scope['install'].__code__)==code_key(original.__code__),'Exact decode-adapted installer; no callback overwrite')
 state=allocate_state(torch,r.device);state.update(runner=r,gate=gate,rank=worker.vllm_config.parallel_config.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],validation_started=False,startup=None)
 spec=importlib.util.spec_from_file_location('_prefill_exact_tiled_v2',PRIMITIVE/'kernel.py');kernel=importlib.util.module_from_spec(spec);spec.loader.exec_module(kernel)
 repair=make_repair(state,kernel,torch,triton,aggregate,lambda:selectors._STATE['buffers']['prefill'])
 scope=dict(vars(selectors));exec(compile(install_ast(raw,decode.OLD,decode.NEW,True),str(PACKAGE/'prefilltiled/adapted_parent_selectors.py'),'exec'),scope)
 changed=FunctionType(scope['install'].__code__,vars(selectors),original.__name__,original.__defaults__);changed.__kwdefaults__=original.__kwdefaults__
 require('_tiled_prefill_repair'not in vars(selectors),'No existing prefill callback');selectors._tiled_prefill_repair=repair;selectors.install=changed;_STATE=state
 return dict(active=True,gate=gate,preallocated_streams=SLOTS,flat_count_arena=True,decode_callback_retained=True)
def status():
 if _STATE is None:return dict(active=False)
 s=_STATE;values=s['sticky'].detach().cpu().tolist();guards=all(bool((x[:GUARD]==-17171).all().item()and(x[-GUARD:]==-17171).all().item())for x in s['allocations']);error=max(x[0]for x in values)
 return dict(active=True,rank=s['rank'],generation=s['generation'],gate=s['gate'],error_code=error,calls=sum(x[1]for x in values),rows=sum(x[2]for x in values),guards=guards,failures=list(s['failures']),streams=dict(s['streams']),validation_started=s['validation_started'],qualification_status_ok=s['validation_started']and error==0 and guards and not s['failures'],startup_status_retained=s['startup'],max_width=MAX_WIDTH,flat_count_arena=True,formal_eligible=False)
def begin_validation():
 require(_STATE is not None and not _STATE['validation_started'],'Onceonly prefill validation boundary');s=_STATE;r=s['runner']
 require(getattr(r,'model',None)is not None and getattr(r,'cudagraph_manager',None)is not None and not r.req_states.req_id_to_index,'Ready before any realrequest')
 before=status();require(before['guards']and not before['failures'],'Startup guard/Python failure retained');s['startup']=before;s['sticky'].zero_();s['validation_started']=True;return status()

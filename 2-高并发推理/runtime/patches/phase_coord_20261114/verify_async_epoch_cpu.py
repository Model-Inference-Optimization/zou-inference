"""Execute pinned native async queue + DP busy-loop methods with CPU fakes.

This is an engine control-flow check, not a model or NCCL correctness test.
Native scheduler accounting is separately executed by verify_cpu.py.
"""
from __future__ import annotations
from collections import Counter,deque
from concurrent.futures import Future
from contextlib import nullcontext
import ast
import copy
import json
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import tempfile
from types import MethodType,SimpleNamespace as S
from typing import cast
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from phase_coord_20261114 import source
from phase_coord_20261114.core_hook import make_core_step
from phase_coord_20261114.coordinator import SharedCoordinator
from phase_coord_20261114.policy import Snapshot
source.verify_sources()
path=source.V/'v1/engine/core.py'
tree=ast.parse(path.read_text())
namespace=dict(time=time,cast=cast,Future=Future,ModelRunnerOutput=object,
               get_watch_dog=lambda:S(feed=lambda:None))

def extract(cls,name):
    c=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    n=copy.deepcopy(next(n for n in c.body if isinstance(n,ast.FunctionDef) and n.name==name))
    n.decorator_list=[]
    mod=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),n],type_ignores=[])
    out={}
    exec(compile(ast.fix_missing_locations(mod),str(path)+'::CPU-epoch','exec'),namespace,out)
    return out[name]

native_queue=extract('EngineCore','step_with_batch_queue')
native_process=extract('EngineCoreProc','_process_engine_step')
native_busy=extract('DPEngineCoreProc','run_busy_loop')
native_sync=extract('DPEngineCoreProc','_has_global_unfinished_reqs')

class FakeScheduler:
    def __init__(self,core,client):
        self.core=core
        self._task3_phase_client=client
        self._task3_phase_stats=Counter()
        self.output_updates=0
    def has_requests(self):
        # All states occur: nonempty async queue, completely idle local rank,
        # queued output draining with no fresh requests, and zero-token schedules.
        return (self.core.step_counter+self.core.dp_rank*3)%13 not in (3,4)
    def has_unfinished_requests(self):return self.has_requests()
    def phase_snapshot(self):
        if not self.has_requests():return Snapshot()
        pending=(self.core.step_counter//4)%4==self.core.dp_rank
        return Snapshot(int(pending),31 if pending else 32,0)
    def schedule(self,throttle):
        step=self.core.step_counter
        tokens=0 if (step+self.core.dp_rank)%11==7 else 128
        return S(total_num_scheduled_tokens=tokens,pending_structured_output_tokens=False,
                 has_structured_output_spec_decode=False,has_structured_output_requests=False)
    def get_grammar_bitmask(self,output):return None
    def update_from_output(self,output,model_output):
        self.output_updates+=1
        return {}

class FakeExecutor:
    is_sleeping=False
    def __init__(self,core):self.core=core
    def execute_model(self,output,non_block):
        if output.total_num_scheduled_tokens:
            self.core.forwards.append((self.core.step_counter,'real'))
        f=Future();f.set_result(S());return f
    def sample_tokens(self,grammar,non_block):
        f=Future();f.set_result(S());return f


def run_rank(directory,rank,out):
    try:
        client=SharedCoordinator(directory,rank,timeout_ms=3,max_delay=2)
        core=S(dp_rank=rank,dp_size=4,current_wave=0,step_counter=0,dp_sync_interval=32,
            engines_running=True,pending_pause=False,ignore_start_dp_wave=False,
            has_coordinator=True,eep_scaling_state=None,enable_fault_tolerance=False,
            batch_queue=deque(maxlen=2),batch_queue_size=2,is_mm_encoder_only=False,
            is_pooling_model=False,num_executed_steps=0,forwards=[],output_queue=queue.SimpleQueue(),
            dp_group=None,vllm_config=S(parallel_config=S(sync_dp_state=lambda *a,**k:(True,False))))
        core.scheduler=FakeScheduler(core,client)
        core.model_executor=FakeExecutor(core)
        core._handle_shutdown=lambda:core.step_counter<72
        core._process_input_queue=lambda:None
        core._maybe_publish_request_counts=lambda:None
        core._should_throttle_prefills=lambda:False
        core.log_error_detail=lambda out:nullcontext()
        core.capture_iteration_details=lambda out:nullcontext()
        core._wait_for_output=lambda future:future.result()
        core._process_aborts_queue=lambda:None
        core._attach_iteration_details=lambda *a:None
        core._attach_weight_version=lambda *a:None
        core.post_step=lambda executed:None
        core.execute_dummy_batch=lambda:core.forwards.append((core.step_counter,'dummy'))
        core.step_fn=MethodType(native_queue,core)
        core._process_engine_step=MethodType(make_core_step(native_process),core)
        core._has_global_unfinished_reqs=MethodType(native_sync,core)
        try:native_busy(core)
        except SystemExit:pass
        # Exactly one actual-model or dummy-model issuance per native DP epoch,
        # including queue fill, queued result drainage and zero-token schedules.
        assert [step for step,kind in core.forwards]==list(range(72)),core.forwards
        assert core.step_counter==72 and core.scheduler._task3_phase_stats['steps']==72
        result={'rank':rank,'epochs':core.step_counter,
                'real':sum(kind=='real' for _,kind in core.forwards),
                'dummy':sum(kind=='dummy' for _,kind in core.forwards),
                'output_updates':core.scheduler.output_updates,
                'phase_stats':dict(core.scheduler._task3_phase_stats)}
        client.close();out.put((result,None))
    except BaseException as e:out.put((None,repr(e)))

def main():
    directory=tempfile.mkdtemp(prefix='async-epoch-',dir=HERE)
    ctx=mp.get_context('fork');out=ctx.Queue()
    procs=[ctx.Process(target=run_rank,args=(directory,r,out)) for r in range(4)]
    for p in procs:p.start()
    results=[out.get(timeout=30) for p in procs]
    for p in procs:p.join(5);assert p.exitcode==0
    assert not any(err for _,err in results),results
    rows=sorted((result for result,_ in results),key=lambda x:x['rank'])
    result={'CPU_only':True,'GPU_qualified':False,'native_methods_executed':[
        'EngineCore.step_with_batch_queue','EngineCoreProc._process_engine_step',
        'DPEngineCoreProc.run_busy_loop','DPEngineCoreProc._has_global_unfinished_reqs'],
        'PP1_async_queue_size':2,'per_rank_epochs':72,'one_forward_or_dummy_per_epoch':True,
        'rank_local_idle_and_zero_token_branches_tested':True,'ranks':rows,
        'limit':'CPU mocked model futures; deployed GPU/NCCL epoch alignment still requires canary'}
    (HERE/'async-epoch-cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()

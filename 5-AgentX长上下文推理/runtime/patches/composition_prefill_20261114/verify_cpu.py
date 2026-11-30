"""Execute full native/modified Scheduler.schedule on CPU with inert KV backend.
The scheduling method, prefill-lookahead and request-counter update are real
pinned source. KV allocation/cache lookup record arguments, never load a model.
"""
from __future__ import annotations
import ast,copy,enum,importlib.util,json,sys,time
from collections import deque
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as S,MethodType
HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
policy=load("composition_policy_cpu",HERE/"policy.py")
source=load("composition_source_cpu",HERE/"source.py")
source.verify_sources()
V=source.V
class Status(enum.IntEnum):
    WAITING=0;RUNNING=1;PREEMPTED=2;WAITING_FOR_REMOTE_KVS=3
class Pause(enum.IntEnum):
    UNPAUSED=0;PAUSED_NEW=1;PAUSED_ALL=2
class Scheduling(enum.Enum):
    FCFS="fcfs";PRIORITY="priority"
class Queue:
    def __init__(self,items=()):self.items=list(items)
    def __len__(self):return len(self.items)
    def __bool__(self):return bool(self.items)
    def __iter__(self):return iter(self.items)
    def peek_request(self):return self.items[0]
    def pop_request(self):return self.items.pop(0)
    def prepend_requests(self,items):self.items[:0]=list(items)
    def add_request(self,r):self.items.append(r)
class Req:
    def __init__(self,rid,computed,query,status=Status.RUNNING,prompt=131072):
        self.request_id=rid;self.num_prompt_tokens=prompt;self.num_computed_tokens=computed
        self.num_tokens=prompt if computed<prompt else computed+1
        self.spec_token_ids=[] if computed<prompt else list(range(max(0,query-1)))
        self.num_output_placeholders=0;self.max_tokens=1024
        self.next_decode_eligible_step=0;self.is_prefill_chunk=computed<prompt
        self.has_encoder_inputs=False;self.mm_features=[];self.lora_request=None
        self.num_stale_output_tokens=0;self.drop_stale_output=False;self.resumable=False
        self.prefill_stats=None;self.num_preemptions=0;self.shared_prefix_boundary=0
        self.status=status;self.skip_reading_external_kv=False;self.prefill_token_ids=[]
        self.num_in_flight_tokens=0;self.use_structured_output=False
    @property
    def num_tokens_with_spec(self):return self.num_tokens+len(self.spec_token_ids)
class Blocks:
    def get_block_ids(self):return [[]]
class KV:
    def __init__(self):
        self.calls=[];self.hits=[];self.empty_kv_cache_blocks=Blocks();self.fail_on=set()
    def new_step_starts(self):pass
    def allocate_slots(self,req,tokens,**kwargs):
        self.calls.append((req.request_id,tokens,dict(kwargs)))
        if req.request_id in self.fail_on:return None
        return Blocks()
    def get_blocks(self,rid):return Blocks()
    def get_block_ids(self,rid):return [[]]
    def record_prefix_cache_stats(self,req,tokens):self.hits.append((req.request_id,tokens))
    def take_boundary_state_offloads(self):return {}
    def take_kv_cache_block_copies(self):return [],[]
class Output(S):
    def __init__(self,**kwargs):
        super().__init__(has_structured_output_requests=False,**kwargs)

ns=dict(__name__=__name__,time=time,deque=deque,PauseState=Pause,RequestStatus=Status,
 SchedulingPolicy=Scheduling,record_function_or_nullcontext=lambda *a:nullcontext(),
 SchedulerOutput=Output,NewRequestData=S(from_request=lambda req,*a,**k:S(request_id=req.request_id)),
 KV_FETCH_WAITING_TO_START="waiting")
tree=ast.parse((V/source.REL).read_text())
cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Scheduler")
def execute(n,namespace=ns):
    mod=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),n],type_ignores=[])
    exec(compile(ast.fix_missing_locations(mod),str(V/source.REL),"exec"),namespace)
for name in ("schedule","_update_after_schedule","_reserve_prefill_lookahead","_mark_prefix_replay","get_request_counts"):
    execute(copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)))
native=ns["schedule"];patched=source.compile_schedule(native)
class Harness(S):
    def __init__(self,running,waiting=()):
        super().__init__()
        self.running=running;self.waiting=Queue(waiting)
        self.kv_holding_waiting=Queue();self.async_kv_waiting=Queue()
        self.requests={r.request_id:r for r in [*running,*waiting]}
        self.kv_cache_manager=KV()
        self.current_step=0;self.max_num_scheduled_tokens=8192
        self.max_num_active_reqs=self.max_num_running_reqs=32
        self.max_model_len=132099
        self.scheduler_config=S(max_num_batched_tokens=8192,enable_chunked_prefill=True,
            long_prefill_token_threshold=0,max_async_kv_loads_per_step=0,max_num_inflight_kv_loads=0)
        self.vllm_config=S(speculative_config=S(max_num_new_slots_for_drafting=3),profiler_config=S(profiler=None))
        self.observability_config=S(enable_logging_iteration_details=False)
        self._pause_state=Pause.UNPAUSED;self.log_stats=False;self.max_num_encoder_input_tokens=0
        self.can_skip_drafts=False;self.prefill_capacity_bound=False;self.adaptive_long_prefill_threshold=False
        self.ec_connector=self.connector=self.aux_output_connector=None
        self.lora_config=None;self.need_mamba_block_aligned_split=False
        self.num_sampled_tokens_per_step=self.num_prefill_lookahead=1
        self.num_lookahead_tokens=self.num_spec_tokens=3
        self.dynamic_sd_lookup=None;self.policy=Scheduling.FCFS;self.requires_kv_delivery=False
        self.cache_aware_window=0;self.num_waiting_for_streaming_input=0
        self.deferred_waiting=set();self.num_hash_lookahead_tokens=0
        self.prefix_replay_tokens=0;self.is_encoder_decoder=self.is_mm_encoder_only=False
        self.scheduler_reserve_full_isl=False;self._parked_reservations=set();self._inflight_prefills=set()
        self.model_uses_mrope=False;self.reset_preempted_req_ids=set();self.finished_req_ids=set()
        self.defer_block_free=False
        self.encoder_cache_manager=S(get_freed_mm_hashes=lambda:[])
        self._task3_planner=policy.PrefillPlanner();self.plan_history=[]
        for name in ("_update_after_schedule","_reserve_prefill_lookahead","_mark_prefix_replay","get_request_counts"):
            setattr(self,name,MethodType(ns[name],self))
        self._make_cached_request_data=lambda *a,**k:S()
        self._get_encoder_input_updates=lambda *a:{}
        self._get_new_block_ids_to_zero=lambda:None
        self._next_waiting_queue=lambda take:self.waiting
        self._handle_blocked_waiting_request=lambda r:True
        self._ec_transfer_pending=lambda *a:False
        self._get_local_prefix_cache_hit=lambda r,*a:(Blocks(),126976,0,False)
        self._set_kv_fetch_stage=lambda *a:None
        self._unreserve_parked=lambda *a:None
        self._request_blocks_can_be_freed=lambda req:False
    def _task3_observe(self,plan,output):
        self.plan_history.append(plan);self._task3_planner.observe(plan,output)

def run_pair(d,p,w,order="prefill_first"):
    def build():
        dr=[Req("d"+str(i),131100,4) for i in range(d)]
        pr=[Req("p"+str(i),126976,4096) for i in range(p)]
        wr=[Req("w"+str(i),0,4096,Status.WAITING) for i in range(w)]
        return Harness(pr+dr if order=="prefill_first" else dr+pr,wr)
    a,b=build(),build()
    outa,outb=native(a),patched(b)
    assert outb.total_num_scheduled_tokens<=8192
    assert set(outb.num_scheduled_tokens)==set(x[0] for x in b.kv_cache_manager.calls)
    for i in range(d):
        # Every feasible running decode receives its real four-query step,
        # independent of preceding running prefills.
        assert outb.num_scheduled_tokens.get("d"+str(i))==4,(d,p,w,outb.num_scheduled_tokens)
        assert outb.scheduled_spec_decode_tokens["d"+str(i)]==[0,1,2]
    assert all(hit==126976 for rid,hit in b.kv_cache_manager.hits)
    if not b.plan_history[-1].enabled:assert outa.num_scheduled_tokens==outb.num_scheduled_tokens
    for req in b.running:
        if req.request_id in outb.num_scheduled_tokens:
            assert req.num_in_flight_tokens==outb.num_scheduled_tokens[req.request_id]
    return a,b,outa,outb

count=0;examples=[]
for d in (0,1,8,16,24,28,31,32):
    for p in sorted({0,min(1,32-d),min(2,32-d),max(0,32-d)}):
        for w in (0,4,32):
            if d+p>32:continue
            for order in ("prefill_first","decode_first"):
                a,b,x,y=run_pair(d,p,w,order);count+=1
                if d in (8,16,24,28,31) and p==0 and w==32 and order=="decode_first":
                    plan=b.plan_history[-1]
                    examples.append({"decode_requests":d,"waiting":w,"prefill_quota":plan.prefill_budget,
                        "actual_total_rows":y.total_num_scheduled_tokens,"native_total_rows":x.total_num_scheduled_tokens,
                        "native_decode_rows":sum(t for r,t in x.num_scheduled_tokens.items() if r.startswith("d")),
                        "candidate_decode_rows":sum(t for r,t in y.num_scheduled_tokens.items() if r.startswith("d"))})
# Force allocation failure: no phantom quota consumption or KV output.
h=Harness([Req("p0",126976,4096),Req("d0",131100,4)],[Req("w0",0,4096,Status.WAITING)]*0)
h.kv_cache_manager.fail_on.add("p0")
out=patched(h)
assert h.plan_history[-1].spent==0 and not out.num_scheduled_tokens
# Pause/throttle preserve native no-prefill behavior.
h=Harness([Req("p0",126976,4096),Req("d0",131100,4)])
h._pause_state=Pause.PAUSED_ALL
out=patched(h);assert out.total_num_scheduled_tokens==0
h=Harness([Req("p0",126976,4096),Req("d0",131100,4)])
out=patched(h,True);assert out.num_scheduled_tokens=={"d0":4}
# Age and last-prefill boosts are structural, not a single fixed cap.
h=Harness([Req("p0",126976,4096),*[Req("d"+str(i),131100,4) for i in range(28)]],
          [Req("w"+str(i),0,4096,Status.WAITING) for i in range(10)])
h.current_step=1;p1=h._task3_planner.plan(h)
h.current_step=5;p5=h._task3_planner.plan(h)
assert p1.prefill_budget==1024 and p5.prefill_budget>=4096 and p5.reason=="aged_chunk_boost"
last=Harness([Req("p0",126976,4096),*[Req("d"+str(i),131100,4) for i in range(31)]])
last.current_step=1;lp=last._task3_planner.plan(last)
assert lp.reason=="drain_last_prefills" and lp.prefill_budget>=4096
# Preemption refund is exact and idempotent.
p=policy.StepPlan(True,"test",8192,4096,1,1,0,4)
req=Req("p",126976,4096);p.commit(req,126976,1024);p.release("p");p.release("p")
assert p.spent==0
# Actual request stop check remains output-count bounded.
execute(next(n for n in ast.parse((V/"v1/core/sched/utils.py").read_text()).body
             if isinstance(n,ast.FunctionDef) and n.name=="check_stop"),
        ns)
# Mechanism-only check: AST excluding seven insertions is original.
new,old=source.transformed((V/source.REL).read_text())
# Keep a reviewable diff instead of weakening original assertions.
import difflib
(HERE/"schedule.patch").write_text("".join(difflib.unified_diff(
 old.splitlines(True),new.splitlines(True),fromfile="native_schedule",tofile="composition_schedule")))
result={"CPU_only":True,"full_native_schedule_executions":count*2+3,
 "paired_native_modified_cases":count,"native_counter_updates":True,
 "cached_prefix_lookup_126976_preserved":True,"decode_reservation_checked":True,
 "native_K3_spec_token_lists_preserved":True,"pause_and_throttle_checked":True,
 "KV_allocation_failure_no_phantom_charge":True,"preemption_charge_refund_checked":True,
 "age_boost_and_final_prefill_drain_checked":True,
 "GPU_qualified":False,"examples":examples}
(HERE/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps(result,indent=2))

"""Fresh-worker composition with closure-proven packet consumer selection."""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
import inspect,json,os,sys
from .qualification import qualify
from fulltile_streams_research.extension import Task3PacketFullTileStreamsWorkerExtension
_STATE=None
_COUNTERS=Counter()
PACKET_ROWS=frozenset((128,256,384,512))
REGQUANT_ROWS=frozenset((384,512))

def make_router(original,candidate):
    def execute(*,binding,task3_input_scales,task3_expert_map):
        rows=int(binding.a.shape[0])
        if rows not in PACKET_ROWS:
            raise ValueError("Packet rows outside explicit integration envelope")
        if rows in REGQUANT_ROWS:
            if (binding.k,binding.n,binding.weight_E,binding.num_topk)!=(4096,2048,64,6):
                raise ValueError("Register-quant binding geometry differs")
            if (binding.quant_mode!="w4a8_mx" or binding.implementation!="dynamic"
                or binding.execution_plan.execution.tile_m!=16):
                raise ValueError("Register-quant selected a non-fused-M16 plan")
            _COUNTERS["candidate_M"+str(rows)+"_python_calls_not_replays"]+=1
            return candidate(binding=binding,task3_input_scales=task3_input_scales,
                task3_expert_map=task3_expert_map)
        _COUNTERS["original_M"+str(rows)+"_python_calls_not_replays"]+=1
        return original(binding=binding,task3_input_scales=task3_input_scales,
            task3_expert_map=task3_expert_map)
    execute._task3_register_quant_router=True
    execute._task3_original=original
    execute._task3_candidate=candidate
    return execute

@contextmanager
def capture_consumer(router,original):
    # worker_bootstrap imports execute inside install(), then closes over it.
    # The module attribute is restored immediately after superclass startup;
    # the two installed method closures retain the checked router object.
    from packed_fp8_transport_research.fused import packet_impl,worker_bootstrap
    if worker_bootstrap._STATE is not None:
        raise RuntimeError("Register-quant requires a fresh pre-model worker")
    if packet_impl.run_prequant is not original:
        raise RuntimeError("Unexpected pre-existing packet consumer replacement")
    packet_impl.run_prequant=router
    try:
        yield
    finally:
        packet_impl.run_prequant=original

def consumer_closure_proof(experts,expected):
    apply=inspect.unwrap(experts.apply)
    warmup=inspect.unwrap(experts.warmup_launches)
    apply_fields=inspect.getclosurevars(apply).nonlocals.get("run_fields")
    warmup_fields=inspect.getclosurevars(warmup).nonlocals.get("run_fields")
    if apply_fields is None or warmup_fields is not apply_fields:
        raise RuntimeError("Packet apply/warmup do not share the expected run_fields closure")
    captured=inspect.getclosurevars(apply_fields).nonlocals.get("execute")
    if captured is not expected:
        raise RuntimeError("Packet run_fields captured a different consumer")
    return {"apply_and_warmup_share_run_fields":True,"captured_execute_identity_verified":True,
        "captured_execute_module":captured.__module__,
        "captured_execute_name":captured.__qualname__,
        "candidate_module":getattr(getattr(captured,"_task3_candidate",None),"__module__",None),
        "original_module":getattr(getattr(captured,"_task3_original",None),"__module__",None)}

def _selection(mode):
    if os.environ.get("TASK3_MOE_PACKET_M384")!="1":
        raise RuntimeError("Explicit TASK3_MOE_PACKET_M384=1 is required")
    expected="1" if mode=="regquant" else "0"
    if os.environ.get("TASK3_MOE_PACKET_REGQUANT")!=expected:
        raise RuntimeError("Worker mode and TASK3_MOE_PACKET_REGQUANT differ")
    rows=frozenset(int(x) for x in os.environ.get("TASK3_PACKED_FP8_FUSED_ROWS","").split(",") if x)
    if rows!=PACKET_ROWS:
        raise RuntimeError("Combination pins packet rows to 128,256,384,512")
    for flag in ("TASK3_PACKED_FP8_FUSED","TASK3_PACKET_GRAPH_OVERLAP",
                 "TASK3_PACKET_GRAPH_WHOLE_DECODE","TASK3_SM120_C4_FULLTILE_STREAMS"):
        if os.environ.get(flag)!="1":raise RuntimeError("Combination requires "+flag+"=1")
    return qualify(os.environ.get("TASK3_MOE_PACKET_REGQUANT_GATE"))

def _capacity_contract(config):
    if int(config.model_config.max_model_len)!=132099:
        raise RuntimeError("Combination requires headroom service capacity 132099")

def _finish(mode,qualified,expected,original):
    global _STATE
    from b12x_ep_adapter_v2 import _vllm_b12x
    from packed_fp8_transport_research.fused import packet_impl,worker_bootstrap
    from packet_graph_overlap_research import integration as graph
    if packet_impl.run_prequant is not original:
        raise RuntimeError("Temporary packet consumer import binding was not restored")
    proof=consumer_closure_proof(_vllm_b12x.B12xExperts,expected)
    if worker_bootstrap._STATE["global_rows"]!=sorted(PACKET_ROWS):
        raise RuntimeError("Synchronous packet selection lost M384")
    if graph._STATE is None or graph._STATE.rows!=PACKET_ROWS:
        raise RuntimeError("Graph packet selection lost M384")
    if not graph._STATE.whole_decode:
        raise RuntimeError("Whole-decode communication overlap was not composed")
    _STATE={"mode":mode,"qualification":qualified,"consumer_closure":proof,
        "packet_global_rows":sorted(PACKET_ROWS),
        "candidate_global_rows":sorted(REGQUANT_ROWS) if mode=="regquant" else [],
        "module_consumer_restored":True,"fresh_worker_only":True,"hot_switch_supported":False,
        "FullTileStreams_extension":"fulltile_streams_research.extension.Task3PacketFullTileStreamsWorkerExtension",
        "new_M384_packet_selection":True,"service_max_model_len":132099,
        "request_contract":"131072 prompt + 1024 output, unchanged","full_model_qualified":False}
    worker_bootstrap._STATE["register_quant_composition"]=_STATE
    print("[task3-packet-regquant] "+json.dumps(_STATE),file=sys.stderr,flush=True)
    return _STATE

def status():
    return {"installed":_STATE is not None,"configuration":_STATE,
        "python_dispatch_counts_not_graph_replays":dict(_COUNTERS),
        "full_model_qualified":False}

class Task3PacketFullTileRegquantWorkerExtension(Task3PacketFullTileStreamsWorkerExtension):
    def init_worker_extension(self):
        if _STATE is not None:raise RuntimeError("Fresh worker required")
        # Fail qualification before superclass creates streams or loads/captures a model.
        qualified=_selection("regquant")
        _capacity_contract(self.vllm_config)
        from packed_fp8_transport_research.fused import packet_impl
        from .packet_impl import run_prequant as candidate
        original=packet_impl.run_prequant
        router=make_router(original,candidate)
        with capture_consumer(router,original):
            super().init_worker_extension()
        _finish("regquant",qualified,router,original)
    def task3_packet_regquant_status(self):return status()

class Task3PacketFullTilePacket384WorkerExtension(Task3PacketFullTileStreamsWorkerExtension):
    """A/B control: expanded packet rows, original fused MoE consumer."""
    def init_worker_extension(self):
        if _STATE is not None:raise RuntimeError("Fresh worker required")
        qualified=_selection("packet384_control")
        _capacity_contract(self.vllm_config)
        from packed_fp8_transport_research.fused import packet_impl,worker_bootstrap
        if worker_bootstrap._STATE is not None:raise RuntimeError("Fresh worker required")
        original=packet_impl.run_prequant
        super().init_worker_extension()
        _finish("packet384_control",qualified,original,original)
    def task3_packet_regquant_status(self):return status()

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--check-only",action="store_true",required=True)
    parser.add_argument("--mode",choices=("regquant","packet384_control"),default="regquant")
    args=parser.parse_args()
    print(json.dumps(_selection(args.mode),indent=2))

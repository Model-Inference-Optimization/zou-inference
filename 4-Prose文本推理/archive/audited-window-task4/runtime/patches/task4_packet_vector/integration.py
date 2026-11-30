"""Explicit fresh-worker producer replacement; transport callbacks stay installed."""
from pathlib import Path
import hashlib,inspect,json,os
ROOT=Path(__file__).resolve().parent
_STATE=None

def verify_sources():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    for name,want in manifest["sources"].items():
        path=Path(name) if Path(name).is_absolute() else ROOT/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=want:
            raise RuntimeError("Packet vector source drift: "+str(path))
    return manifest

def verify_gate(path,manifest):
    evidence=json.loads(Path(path).read_text())
    if not evidence.get("passed") or evidence.get("status")!="packet_vector_GPU_passed":
        raise RuntimeError("Complete packet vector GPU gate required")
    if evidence.get("sources")!=manifest["sources"]:
        raise RuntimeError("Packet vector GPU gate source closure mismatch")
    cases=evidence.get("cases",[])
    required={(m,i) for m in manifest["gate_rows"] for i in (4,8)}
    if {(r.get("rows"),r.get("id_bytes")) for r in cases}!=required or len(cases)!=len(required):
        raise RuntimeError("Complete packet vector case matrix required")
    if not all(r.get("passed") for r in cases):raise RuntimeError("Failed packet vector case")
    if not evidence.get("all_bf16_codes") or not evidence.get("cross_stream_event_handoff"):
        raise RuntimeError("Missing BF16 or lifetime coverage")
    return evidence

def replace_producer(original,packet,graph,producer,pf_cls):
    if packet._STATE is None or graph._STATE is None or graph._STATE.producer is not original:
        raise RuntimeError("Install reviewed packet/graph producer composition first")
    if original.quantize_packet.__module__!="packed_fp8_transport_research.fused.source_quant_packet":
        raise RuntimeError("Unexpected preexisting packet producer replacement")
    if inspect.getclosurevars(pf_cls.prepare).nonlocals.get("producer") is not original:
        raise RuntimeError("Synchronous prepare did not retain reviewed producer module")
    original.quantize_packet=producer.quantize_packet
    original.warmup=producer.warmup
    if graph._STATE.producer.quantize_packet is not producer.quantize_packet:
        raise RuntimeError("Graph producer binding was not replaced")
    if inspect.getclosurevars(pf_cls.prepare).nonlocals["producer"].quantize_packet is not producer.quantize_packet:
        raise RuntimeError("Synchronous producer binding was not replaced")

def install(worker):
    global _STATE
    if _STATE is not None:return _STATE
    if os.environ.get("TASK4_PACKET_VECTOR")!="1":raise RuntimeError("Explicit packet vector opt-in required")
    if getattr(worker.model_runner,"model",None) is not None or getattr(worker.model_runner,"cudagraph_manager",None) is not None:
        raise RuntimeError("Packet vector requires pre-model fresh worker")
    manifest=verify_sources()
    gate=Path(os.environ["TASK4_PACKET_VECTOR_GATE"]).resolve()
    if not gate.is_relative_to(ROOT.parents[2]/"results"):raise RuntimeError("Packet vector gate outside task4/results")
    verify_gate(gate,manifest)
    from packed_fp8_transport_research.fused import source_quant_packet as original,worker_bootstrap as packet
    from packet_graph_overlap_research import integration as graph
    from . import producer
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
    replace_producer(original,packet,graph,producer,naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular)
    _STATE=dict(active=True,generation=os.environ.get("TASK4_LAUNCH_GENERATION"),sources=manifest["sources"],
        gate=str(gate),gate_sha256=hashlib.sha256(gate.read_bytes()).hexdigest(),
        replacement="module producer functions shared by eager/mixed/graph adapter",
        packet_layout_changed=False,collective_protocol_changed=False,event_protocol_changed=False,
        captured_graphs_hot_switch_supported=False,model_correctness="pending",end_to_end_gain=None)
    return _STATE

def status():return _STATE or {"active":False}

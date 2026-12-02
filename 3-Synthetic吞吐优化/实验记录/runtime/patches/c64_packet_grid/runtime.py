"""Capture-only CTA cap for selected C64 packet MoE; imports are CPU-inert."""
from collections import Counter
from functools import wraps
from pathlib import Path
import ast, hashlib, json, os, sys

ENV = "SYN_C64_PACKET_GRID_CAP"
CAPS = (188, 256, 320)
ROWS = frozenset((128,140,160,180,192,200,220,224,240,256,260,280,300,320,340,360,380,384))
PARENT_CTAS = 376
MARKER = "[syn-c64-packet-grid] "
PINS = {
    "packet_impl.py": "0e3721cff6ae8ac92614d4c2c9754587642f7cf20de54d1f78ec19587c499693",
    "packet_dynamic.py": "ead9c44dd912330f91e1c085b62befbfd7fa415d5799b1bbe8cea70224a95e07",
    "packet_silu.py": "efa1c74f13947e6e01f8e06f30b80288276233b12137d79485f58aa3ddc365d7",
}
_STATE = None
COUNTERS = Counter()

def validate_cap(cap):
    if type(cap) is not int or cap not in CAPS:
        raise ValueError("Explicit C64 packet CTA cap must be 188, 256 or 320")
    return cap

def with_capture_cap(original, is_capturing, report, cap):
    """Keep the exact compiled object/kwargs; change only its runtime grid scalar."""
    validate_cap(cap)
    seen = set()
    @wraps(original)
    def resolve(experts, rows, hidden, intermediate, topk, max_rows, **kwargs):
        compiled, ctas = original(experts, rows, hidden, intermediate, topk, max_rows, **kwargs)
        if (
            (experts, hidden, intermediate, topk) != (64,4096,2048,6)
            or rows not in ROWS
            or kwargs.get("planned_num_tokens") != rows
            or kwargs.get("planned_tile_m") not in (16,32)
            or kwargs.get("activation") != "silu"
            or kwargs.get("quant_mode") != "w4a8_mx"
            or kwargs.get("w4a8_repacked") is not True
            or any(kwargs.get(k) for k in (
                "w4a8_n64_repacked", "nvfp4_materialize_intermediate",
                "direct_routing", "deterministic_output", "external_route_plan",
                "trellis_bits", "trellis_intermediate_hadamard"))
            or kwargs.get("mac_override") != PARENT_CTAS
            or ctas != PARENT_CTAS
            or not is_capturing()
        ):
            COUNTERS["fallback_resolver_calls_not_replays"] += 1
            return compiled, ctas
        COUNTERS["selected_capture_resolver_calls_not_replays"] += 1
        key = rows, kwargs["planned_tile_m"], str(kwargs.get("topk_ids_dtype"))
        if key not in seen:
            seen.add(key)
            report({"event":"capture", "global_rows":rows, "routed_rows":rows*topk,
                    "planned_tile_m":key[1], "ids_dtype":key[2],
                    "parent_ctas":ctas, "selected_ctas":cap, "applied":True})
        return compiled, cap
    resolve._syn_c64_packet_grid = cap
    return resolve

def verify_sources(root):
    root = Path(root).resolve()
    observed = {}
    for name, expected in PINS.items():
        got = hashlib.sha256((root/name).read_bytes()).hexdigest()
        if got != expected:
            raise RuntimeError("Pinned packet source changed: "+name)
        observed[name] = got
    return observed

def verify_runtime_grid_abi(root):
    """Inspect the pinned real launcher and kernel; never import CUDA modules."""
    root = Path(root)
    impl = ast.parse((root/"packet_impl.py").read_text())
    launch = next(n for n in impl.body if isinstance(n,ast.FunctionDef) and n.name=="_launch_dynamic_flat")
    calls = [n for n in ast.walk(launch) if isinstance(n,ast.Call)]
    resolvers = [n for n in calls if isinstance(n.func,ast.Name) and n.func.id=="_get_dynamic_kernel"]
    uses = [n for n in calls if isinstance(n.func,ast.Name) and n.func.id=="compiled"]
    if len(resolvers)!=1 or len(uses)!=1:
        raise RuntimeError("Packet resolver/launch ABI changed")
    if not any(isinstance(n,ast.Name) and n.id=="mac" for n in uses[0].args):
        raise RuntimeError("Runtime CTA return is not passed to compiled launcher")
    # Verify the resolver return is assigned to exactly (compiled,mac).
    assignments = [n for n in ast.walk(launch) if isinstance(n,ast.Assign)
                   and n.value is resolvers[0]]
    if len(assignments)!=1 or ast.unparse(assignments[0].targets[0])!="(compiled, mac)":
        raise RuntimeError("Packet CTA binding changed")
    dynamic = ast.parse((root/"packet_dynamic.py").read_text())
    grids = [n for n in ast.walk(dynamic) if isinstance(n,ast.Assign)
             and any(isinstance(t,ast.Name) and t.id=="grid" for t in n.targets)
             and "max_active_clusters" in ast.unparse(n.value)]
    if len(grids)!=1 or ast.unparse(grids[0].value)!="(*self.cluster_shape_mn, max_active_clusters)":
        raise RuntimeError("Packet runtime grid binding changed")
    text = (root/"packet_dynamic.py").read_text()
    if "_, _, gdim_z = cute.arch.grid_dim()" not in text:
        raise RuntimeError("Packet kernel does not read actual gridDim.z")
    barriers = [n for n in ast.walk(dynamic) if isinstance(n,ast.Call)
                and isinstance(n.func,ast.Attribute) and n.func.attr=="_resident_grid_barrier"]
    if not barriers or not all(any(ast.unparse(a)=="Int32(gdim_z)" for a in n.args) for n in barriers):
        raise RuntimeError("Barrier participants differ from runtime grid")
    return {"runtime_return_passed_to_compiled":True,"grid_from_runtime_ctas":True,
            "barrier_from_actual_gridDim_z":True,"resident_barrier_calls":len(barriers)}

def status():
    return {"installation":_STATE, "python_resolver_counts_not_graph_replays":dict(COUNTERS),
            "GPU_numerical_qualified":False,"full_model_qualified":False,
            "hot_switch_supported":False}

def install(worker):
    global _STATE
    if _STATE is not None:
        raise RuntimeError("Fresh worker required; packet grid cannot hot-switch")
    if ENV not in os.environ:
        raise RuntimeError("Explicit packet grid cap required")
    cap = validate_cap(int(os.environ[ENV]))
    from balanced_k4_20261115.overlay import eligible
    from balanced_k4_packet_20261115.policy import selected_rows
    from vllm.config import CUDAGraphMode
    config = worker.vllm_config
    if (not eligible(config)
            or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
            or not ROWS.issubset(selected_rows())
            or os.environ.get("TASK3_PACKET_GRAPH_OVERLAP") != "1"):
        raise RuntimeError("Expected selected K4 packet decode profile")
    runner = getattr(worker,"model_runner",None)
    if runner is None or getattr(runner,"model",None) is not None or getattr(runner,"cudagraph_manager",None) is not None:
        raise RuntimeError("Install before fresh model/graph loading")
    from packed_fp8_transport_research.fused import packet_impl
    root = Path(__file__).resolve().parent.parent/"packed_fp8_transport_research/fused"
    source = root/"packet_impl.py"
    original = packet_impl._get_dynamic_kernel
    if (Path(packet_impl.__file__).resolve()!=source
            or Path(original.__code__.co_filename).resolve()!=source
            or hasattr(original,"__wrapped__")):
        raise RuntimeError("Unexpected packet resolver binding")
    pins = verify_sources(root)
    abi = verify_runtime_grid_abi(root)
    import torch
    identity = {"pid":os.getpid(),"rank":config.parallel_config.data_parallel_rank,
                "generation":os.environ.get("TASK4_LAUNCH_GENERATION")}
    def report(payload):
        print(MARKER+json.dumps({**identity,**payload},sort_keys=True),file=sys.stderr,flush=True)
    packet_impl._get_dynamic_kernel = with_capture_cap(
        original,torch.cuda.is_current_stream_capturing,report,cap)
    _STATE = {**identity,"cap_ctas":cap,"rows":sorted(ROWS),"source_pins":pins,"runtime_abi":abi,
              "changes":"capture runtime grid scalar only; exact compiled object retained",
              "model_quality":"pending","official_throughput_claim":None}
    report({"event":"installed",**_STATE})
    return status()

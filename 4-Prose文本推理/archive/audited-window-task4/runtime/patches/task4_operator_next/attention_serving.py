"""Fresh-worker attention footer loader. Independent from frozen candidate012."""
from pathlib import Path
import hashlib,json,math,os,sys
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
_STATE=None
def verify_gate(path,manifest):
    gate=Path(path).resolve()
    if not gate.is_relative_to(TASK4/"results"):
        raise RuntimeError("Attention evidence must belong to task4/results")
    evidence=json.loads(gate.read_text())
    if evidence.get("status")!="GPU_gate_passed" or evidence.get("passed") is not True or evidence.get("GPU_launched") is not True or evidence.get("physical_gpu") not in ("4","5","6","7"):
        raise RuntimeError("Attention footer requires completed GPU correctness gate")
    modules=evidence.get("modules",{})
    for key in ("upstream_sha256","candidate_sha256"):
        if modules.get(key)!=manifest[key]:
            raise RuntimeError("Attention footer stale source closure: "+key)
    if modules.get("candidate_name")!=manifest["module_name"]:
        raise RuntimeError("Attention footer module identity mismatch")
    reference=ROOT.parent/manifest["comparison_reference"]/"manifest.json"
    if hashlib.sha256(reference.read_bytes()).hexdigest()!=manifest["comparison_reference_manifest_sha256"]:
        raise RuntimeError("Attention footer frozen reference manifest drift")
    reference_manifest=json.loads(reference.read_text())
    if modules.get("reference_manifest_sha256")!=manifest["comparison_reference_manifest_sha256"]:
        raise RuntimeError("Attention footer reference identity mismatch")
    if modules.get("reference_candidate_sha256")!=reference_manifest["candidate_sha256"]:
        raise RuntimeError("Attention footer reference source closure mismatch")
    cases=evidence.get("cases",[])
    expected={f"{mode}-long-r{n}" for mode in ("c4_fulltile","c128_masked") for n in (64,129,1024,4288)}
    expected|={f"{mode}-{suffix}" for mode in ("c4_fulltile","c128_masked") for suffix in ("boundaries","no-sink")}
    actual=[r.get("case",{}).get("id") for r in cases]
    if len(actual)!=12 or set(actual)!=expected:
        raise RuntimeError("Attention footer full twelve-case GPU matrix required")
    for row in cases:
        case=row.get("case",{});ident=case.get("id","");mode=case.get("mode")
        if mode not in ("c4_fulltile","c128_masked") or not ident.startswith(mode+"-"):
            raise RuntimeError("Attention footer wrong kernel mode")
        if "-long-r" in ident:
            rows=int(ident.rsplit("-r",1)[1]);prefixes=[126976,258048];sink=True;holes=True
        elif ident.endswith("-boundaries"):
            rows=65;prefixes=[123,255];sink=True;holes=False
        else:
            rows=65;prefixes=[0,127];sink=False;holes=False
        if case.get("rows")!=rows or case.get("prefixes")!=prefixes or case.get("sink") is not sink or case.get("holes") is not holes or case.get("empty_first") is not True or case.get("lengths")!=[rows//2,rows-rows//2] or case.get("ratio")!=(4 if mode=="c4_fulltile" else 128):
            raise RuntimeError("Attention footer case metadata differs from full matrix")
        ratio=4 if mode=="c4_fulltile" else 128
        extra_width=512 if ratio==4 else math.ceil(max((p+n)//128 for p,n in zip(prefixes,[rows//2,rows-rows//2]))/64)*64
        if case.get("extra_page")!=(64 if ratio==4 else 2) or case.get("extra_width")!=max(64,extra_width):
            raise RuntimeError("Attention footer KV geometry differs from full matrix")
        checks=row.get("checks",[])
        stages={c.get("stage") for c in checks}
        if not row.get("passed") or len(checks)!=6 or stages!={
            "eager","history0_q_changed","history0_KV_replaced",
            "graph_replay_changed_inputs_0","graph_replay_changed_inputs_1","graph_replay_changed_inputs_2"}:
            raise RuntimeError("Attention footer missing numerical/graph stage")
        required_flags=("passed","output_bytes_equal","lse_bytes_equal","guards","finite_output","lse_has_no_nan","first_empty_row_zero")
        if not all(all(c.get(key) is True for key in required_flags) for c in checks):
            raise RuntimeError("Attention footer failed or incomplete byte/guard check")
        if any(c.get("max_abs")!=0.0 for c in checks):
            raise RuntimeError("Attention footer requires exact numerical equality")
        if not all(c.get("reference_graph_vs_fresh_eager") is True for c in checks if c.get("stage","").startswith("graph_")):
            raise RuntimeError("Attention footer graph replay not compared with fresh inputs")

        if not row.get("history1_unchanged") or not row.get("history1_KV_isolation"):
            raise RuntimeError("Attention footer isolation check incomplete")
    return gate,evidence

def install():
    global _STATE
    if _STATE is not None:return _STATE
    if os.environ.get("TASK4_ATTENTION_PARALLEL_FOOTER")!="1":
        raise RuntimeError("Attention footer explicit opt-in required")
    if os.environ.get("TASK4_ATTENTION_NATIVE_LOAD")=="1":
        raise RuntimeError("Choose exactly one attention factory overlay")
    from task4_attention_third.integration import verify_sources,make_factory
    manifest=verify_sources()
    gate,evidence=verify_gate(os.environ["TASK4_ATTENTION_PARALLEL_GATE"],manifest)
    from flashinfer.jit import mla as jit_mla
    from flashinfer.mla._sparse_mla_sm120 import _execution
    if _execution.get_sparse_mla_sm120_module.cache_info().currsize:
        raise RuntimeError("Attention module already loaded; use a fresh worker")
    original=jit_mla.gen_sparse_mla_sm120_module
    factory=make_factory(original,manifest)
    stats={"factory_calls":0}
    def observed():
        stats["factory_calls"]+=1
        return factory()
    changed=[]
    for name,module in tuple(sys.modules.items()):
        if name.startswith("flashinfer") and getattr(module,"gen_sparse_mla_sm120_module",None) is original:
            module.gen_sparse_mla_sm120_module=observed
            changed.append(name)
    if _execution.gen_sparse_mla_sm120_module is not observed:
        raise RuntimeError("Attention execution factory not replaced")
    _STATE=dict(active=True,module_name=manifest["module_name"],factory_modules=changed,
        candidate_sha256=manifest["candidate_sha256"],upstream_sha256=manifest["upstream_sha256"],
        gate=str(gate),gate_sha256=hashlib.sha256(gate.read_bytes()).hexdigest(),
        stats=stats,generation=os.environ.get("TASK4_LAUNCH_GENERATION"),
        model_correctness="pending",end_to_end_gain=None)
    return _STATE

def status():
    from flashinfer.mla._sparse_mla_sm120 import _execution
    return {**(_STATE or {"active":False}),
        "module_loaded":bool(_execution.get_sparse_mla_sm120_module.cache_info().currsize)}

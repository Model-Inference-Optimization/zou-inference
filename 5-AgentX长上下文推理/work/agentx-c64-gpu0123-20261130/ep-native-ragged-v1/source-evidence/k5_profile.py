"""Exact fresh-process K5/q6 profile over the source-pinned selected stack."""
from pathlib import Path
import ast, functools, hashlib, importlib, json, sys

HERE = Path(__file__).resolve().parent
PROFILE = "syn-k5-context320k-budget8576-v1"
_STATE = None

def verify_sources():
    manifest = json.loads((HERE/"source-manifest.json").read_text())
    for path, expected in manifest["files"].items():
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if got != expected:
            raise RuntimeError("K5 profile source drift: "+path)
    return manifest

def compile_exact(module, name, replacements):
    """Compile only one exact pinned function into its original mapped globals."""
    source = Path(module.__file__).read_text()
    tree = ast.parse(source)
    found = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(found)!=1:
        raise RuntimeError("Unique function required: "+name)
    node = found[0]
    text = "\n".join(source.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    old = getattr(module,name)
    if old.__closure__:
        raise RuntimeError("Unexpected closure in profile function: "+name)
    counts = []
    for before,after,count in replacements:
        if text.count(before)!=count:
            raise RuntimeError("K5 anchor drift "+name+": "+repr(before))
        text = text.replace(before,after)
        counts.append({"anchor":before,"count":count})
    namespace = {}
    exec(compile("from __future__ import annotations\n"+text,
                 str(HERE/("compiled_"+module.__name__.split(".")[-1]+".py"))+":"+name,
                 "exec",dont_inherit=True),module.__dict__,namespace)
    fn = functools.update_wrapper(namespace[name],old)
    fn._syn_k5_profile = PROFILE
    return fn,{"module":module.__name__,"name":name,"replacements":counts,
               "compiled_source_sha256":hashlib.sha256(text.encode()).hexdigest()}

def install_profile_bindings():
    global _STATE
    if _STATE is not None:
        return _STATE
    manifest = verify_sources()
    from balanced_k4_20261115 import overlay, mixed_overlay, mixed_policy
    from balanced_k4_20261115 import ragged_overlay, ragged_policy, binding
    if (overlay._STATE is not None or overlay._MANAGERS
            or mixed_overlay._STATE is not None or ragged_overlay._STATE is not None):
        raise RuntimeError("K5 profile must precede all worker profile installation")
    if hasattr(overlay.eligible,"_syn_k5_profile"):
        raise RuntimeError("Conflicting K5 profile module identity")
    mutations = [
      (overlay,"eligible",[
        ('m.max_model_len in (132099, 327680)','m.max_model_len == 327680',1),
        ('("dspark",4)','("dspark",5)',1)]),
      (overlay,"make_manager_init",[
        ('max(decode_query_lens)!=5','max(decode_query_lens)!=6',1),
        ('target K4 graph manager','target K5 graph manager',1)]),
      (overlay,"install",[
        ('DBO K4 nonadaptive','DBO K5 nonadaptive',1),
        ('_supports_native_decode(5)','_supports_native_decode(6)',1),
        ('self.vllm_config,5)','self.vllm_config,6)',1),
        ('up to 160, query bound 5','up to 192, query bound 6',1),
        ('fixed K4 DFlash','fixed K5 DFlash',1)]),
      (mixed_overlay,"install_worker",[
        ('spec.num_speculative_tokens != 4','spec.num_speculative_tokens != 5',1),
        ('"K4 required"','"K5 required"',1),
        ('"speculative_tokens": 4','"speculative_tokens": 5',1),
        ('"pure_decode_max_rows": 160','"pure_decode_max_rows": 192',1),
        ('"K4 mixed candidate only reviewed','"K5 mixed candidate only reviewed',1)]),
      (mixed_policy,"decide",[
        ('max(counts) <= 160','max(counts) <= 192',1)]),
      (ragged_policy,"plan",[
        ('max(counts)<=160','max(counts)<=192',1)]),
      (binding,"install",[
        ('"speculative_tokens":4','"speculative_tokens":5',1),
        ('"decode_query_bound":5','"decode_query_bound":6',1),
        ('"decode_max_rows":160','"decode_max_rows":192',1)]),
    ]
    prepared = [(m,n,*compile_exact(m,n,r)) for m,n,r in mutations]
    # All source/anchor validation completes before any original namespace changes.
    for module,name,fn,_ in prepared:
        setattr(module,name,fn)
    overlay.PROFILE = PROFILE
    ragged_overlay.plan = ragged_policy.plan
    scheduler = sys.modules.get("balanced_k4_20261115.base_scheduler")
    if scheduler is not None:
        scheduler.eligible = overlay.eligible
    _STATE = {"profile":PROFILE,"speculative_tokens":5,"target_query_bound":6,
              "max_target_decode_rows":192,"max_model_len":327680,
              "scheduler_budget":8576,"max_num_seqs":32,
              "changes":[r for _,_,_,r in prepared],
              "source_manifest_sha256":hashlib.sha256((HERE/"source-manifest.json").read_bytes()).hexdigest(),
              "native_source_pins":manifest["native_source_pins"],
              "packet_catalogue":"unchanged selected K4 catalogue through640; q6 global768 separate FP8 fallback",
              "small_decode_packet_policy":"original separate FP8 fallback for unselected bins including768",
              "draft":"native DSpark and DFlash graph code unchanged",
              "GPU_qualified":False}
    return _STATE

def status():
    return _STATE

"""Opt-in uniform K4 target DBO graphs; existing mixed/varlen paths preserved."""
from pathlib import Path
from collections import Counter
import ast, functools, hashlib, json, os, sys
PINS={"v1/worker/gpu/cudagraph_utils.py":"ff3e61e2a309cf900bd7b07e736614f64715b5de2608b2b558513e7916b3f548",
      "v1/worker/gpu/dp_utils.py":"7e4755b4d6ea47c777dfdd4db1446129bc24872db8e06ad6b18b5a0636eed39f"}
V=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
VALID_REQS=(14,16,18,20,22,24,26,28,30,32)
STATS=Counter()
MANAGERS=[]
INSTALLED=False
ENABLED=True

def consensus(matrix):
    """Reuse the existing CPU 7xDP agreement; no extra collective."""
    rows=matrix.tolist()
    if len(rows)!=7 or any(len(r)!=4 for r in rows):return None
    tokens,modes,queries,bounds,allows,requests,_=rows
    n=requests[0]
    if n not in VALID_REQS:return None
    if requests!=[n]*4 or tokens!=[5*n]*4:return None
    if queries!=[5]*4 or bounds!=[5]*4 or allows!=[1]*4:return None
    # FULL is checked with the native enum by the caller.
    return n if len(set(modes))==1 else None

def add_candidates(manager,Desc,Mode):
    if not (manager.varlen_decode and manager.decode_query_len==5
            and manager.ubatch_runner is not None
            and manager.cudagraph_mode==Mode.FULL_DECODE_ONLY):return
    if manager.max_num_reqs!=32 or manager.lora_capture_cases!=[0]:
        raise RuntimeError("Uniform K4 graph profile drift")
    twins={n:Desc(cg_mode=Mode.FULL,num_tokens=5*n,num_reqs=n,
                  uniform_token_count=5,max_query_len=5,num_ubatches=2)
           for n in VALID_REQS}
    descs=manager._capture_descs[Mode.FULL]
    assert not any(d.num_ubatches>1 for d in descs)
    descs.extend(twins.values())
    descs.sort(key=lambda d:(d.num_tokens,d.num_ubatches),reverse=True)
    manager._syn_k4_twins=twins
    MANAGERS.append(manager)

def make_init(native,Desc,Mode):
    @functools.wraps(native)
    def init(manager):
        native(manager)
        add_candidates(manager,Desc,Mode)
    return init

def make_dispatch(native,Mode):
    @functools.wraps(native)
    def dispatch(manager,num_reqs,num_tokens,uniform_token_count,num_active_loras,
                 max_query_len=None,num_ubatches=1):
        if (manager._graphs_captured and num_ubatches==2 and uniform_token_count==5
                and max_query_len==5 and num_active_loras==0
                and num_tokens==5*num_reqs):
            desc=getattr(manager,"_syn_k4_twins",{}).get(num_reqs)
            if desc is not None:return desc
        return native(manager,num_reqs,num_tokens,uniform_token_count,num_active_loras,
                      max_query_len,num_ubatches)
    return dispatch

def choose(matrix,manager,Mode,Sync,skip_drafts):
    if not ENABLED:return None
    n=consensus(matrix)
    if n is None:
        STATS["shape_fallback"]+=1;return None
    if manager is None or int(matrix[1,0])!=Mode.FULL.value:
        STATS["eager_fallback"]+=1;return None
    desc=manager.dispatch(n,5*n,5,0,max_query_len=5,num_ubatches=2)
    if desc.cg_mode!=Mode.FULL or desc.num_tokens!=5*n or desc.num_ubatches!=2:
        STATS["uncaptured_fallback"]+=1;return None
    STATS["uniform_k4_two_lane"]+=1
    count=STATS["uniform_k4_two_lane"]
    if count<=4 or count&(count-1)==0:
        print("[syn-uniform-k4-path] "+json.dumps({"selected":count,"requests_per_rank":n,
              "tokens_per_rank":5*n,"ubatches":2}),file=sys.stderr,flush=True)
    return desc,Sync(num_tokens_across_dp=matrix[0].clone(),uniform_token_count=5,
                     max_query_len=5,eager=False,num_reqs=n,skip_drafts=skip_drafts)

def compiled_sync(namespace,node):
    tree=ast.parse(ast.unparse(node))
    fn=tree.body[0]
    matches=[i for i,n in enumerate(fn.body) if isinstance(n,ast.If)
             and "allow_ubatching_across_dp" in ast.unparse(n.test)]
    if len(matches)!=1:raise RuntimeError("Unique consensus branch missing")
    block=ast.parse("""
_syn_k4_result = _syn_k4_choose(tensor, cudagraph_manager, CUDAGraphMode, DPSyncState, skip_drafts)
if _syn_k4_result is not None:
    return _syn_k4_result
""").body
    fn.body[matches[0]:matches[0]]=block
    namespace["_syn_k4_choose"]=choose
    module=ast.Module(body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),fn],type_ignores=[])
    out={}
    exec(compile(ast.fix_missing_locations(module),str(Path(__file__).with_name("compiled_sync.py")),"exec"),namespace,out)
    return out[fn.name]

def install(worker):
    global INSTALLED
    if os.environ.get("TASK3_UNIFORM_K4_DBO_GRAPH")!="1":return {"installed":False}
    if INSTALLED:raise RuntimeError("Fresh worker required")
    from balanced_k4_20261115.overlay import eligible
    from balanced_k4_20261115 import ragged_overlay
    if not eligible(worker.vllm_config):raise RuntimeError("K4 stack configuration drift")
    p=worker.vllm_config.parallel_config
    if (p.num_ubatches,p.dbo_decode_token_threshold,p.dbo_prefill_token_threshold)!=(2,256,256):
        raise RuntimeError("Expected unchanged 256/256 thresholds,2lanes")
    if os.environ.get("TASK3_PACKET_GRAPH_OVERLAP")!="1":raise RuntimeError("Qualified packet graph adapter required")
    for rel,digest in PINS.items():
        if hashlib.sha256((V/rel).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Pinned source changed:"+rel)
    from vllm.v1.worker.gpu import cudagraph_utils as cg,dp_utils
    if dp_utils.sync_cudagraph_and_dp_padding.__code__.co_filename!=str(Path(ragged_overlay.__file__).with_name("ragged_native_dp.py")):
        raise RuntimeError("Expected existing ragged consensus overlay")
    # Build from the same reviewed ragged AST; only insert the strict fast path.
    patched=compiled_sync(dp_utils.__dict__,ragged_overlay.transformed_node())
    cg.CudaGraphManager._init_candidates=make_init(cg.CudaGraphManager._init_candidates,
                                                  cg.BatchExecutionDescriptor,cg.CUDAGraphMode)
    cg.CudaGraphManager.dispatch=make_dispatch(cg.CudaGraphManager.dispatch,cg.CUDAGraphMode)
    dp_utils.sync_cudagraph_and_dp_padding=patched
    INSTALLED=True
    return status()

def status():
    return {"installed":INSTALLED,"diagnostic_route_enabled":ENABLED,"counters":dict(STATS),
            "valid_requests":VALID_REQS,
            "managers":[{"bound":m.decode_query_len,"varlen":m.varlen_decode,
                         "twins":[{"requests":n,"tokens":d.num_tokens,"lanes":d.num_ubatches}
                                  for n,d in getattr(m,"_syn_k4_twins",{}).items()],
                         "captured":m._graphs_captured} for m in MANAGERS],
            "GPU_numerical_qualified":False}

def set_diagnostic_enabled(enabled):
    """Idle-only reference/candidate diagnostics; never use during official runs."""
    global ENABLED
    ENABLED=bool(enabled)
    return status()

"""Source-pinned process-local B1 capacity over the selected K4 stack."""
from pathlib import Path
import ast, functools, hashlib, importlib, json, sys, textwrap
HERE=Path(__file__).resolve().parent
PROFILE="syn-c64-k4-prefill-b1-budget4288-v1"
LOCAL_ROWS=4288
GLOBAL_ROWS=4*LOCAL_ROWS
_STATE=None
_SCHEDULER_STATE=None
_GATHER_CALLS=[]

def verify_sources():
    manifest=json.loads((HERE/"source-manifest.json").read_text())
    for path,expected in manifest["files"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
            raise RuntimeError("B1 source drift: "+path)
    return manifest

def compile_exact(module,name,replacements,cls=None):
    raw=Path(module.__file__).read_text()
    tree=ast.parse(raw)
    body=tree.body
    owner=module
    if cls is not None:
        matches=[n for n in body if isinstance(n,ast.ClassDef) and n.name==cls]
        if len(matches)!=1: raise RuntimeError("Unique class required: "+cls)
        body=matches[0].body
        owner=getattr(module,cls)
    nodes=[n for n in body if isinstance(n,ast.FunctionDef) and n.name==name]
    if len(nodes)!=1: raise RuntimeError("Unique B1 function required: "+name)
    node=nodes[0]
    text=textwrap.dedent("\n".join(raw.splitlines()[node.lineno-1:node.end_lineno])+"\n")
    old=getattr(owner,name)
    if old.__closure__ and not (cls=="WholePrefillScheduler" and name=="__init__"
                                 and old.__code__.co_freevars==("__class__",)):
        raise RuntimeError("Unexpected B1 closure: "+name)
    checks=[]
    for before,after,count in replacements:
        if text.count(before)!=count:
            raise RuntimeError("B1 anchor drift "+name+": "+repr(before))
        text=text.replace(before,after)
        checks.append(dict(anchor=before,count=count))
    if cls and "super()" in text:
        raise RuntimeError("Extracted class method still has zero-argument super")
    scope={}
    exec(compile("from __future__ import annotations\n"+text,
         str(HERE/("compiled_"+module.__name__.split(".")[-1]+".py"))+":"+name,
         "exec",dont_inherit=True),module.__dict__,scope)
    fn=functools.update_wrapper(scope[name],old)
    fn._c64_prefill_one_profile=PROFILE
    return fn,dict(module=module.__name__,cls=cls,name=name,replacements=checks,
                   compiled_source_sha256=hashlib.sha256(text.encode()).hexdigest())

def make_gather_installer(native,module):
    if getattr(native,"_c64_prefill_one_profile",None):
        raise RuntimeError("Conflicting gather installer")
    @functools.wraps(native)
    def install(*,max_rows=32768,max_cached_bytes=1024**3):
        if max_rows!=32768 or max_cached_bytes!=1024**3:
            raise RuntimeError("Selected gather invocation drift")
        if not _GATHER_CALLS and (module._installed or module._pool is not None):
            raise RuntimeError("B1 gather must precede first scope/pool install")
        result=native(max_rows=GLOBAL_ROWS,max_cached_bytes=max_cached_bytes)
        _GATHER_CALLS.append(dict(requested_rows=max_rows,installed_rows=GLOBAL_ROWS,
                                 max_cached_bytes=max_cached_bytes))
        return result
    install._c64_prefill_one_profile=PROFILE
    return install

def install_profile_bindings():
    global _STATE
    if _STATE is not None: return _STATE
    manifest=verify_sources()
    forbidden=("balanced_k4_packet_20261115.extension","balanced_k4_20261115.extension",
               "balanced_k4_20261115.scheduler","cohort_window.scheduler")
    if any(n in sys.modules for n in forbidden):
        raise RuntimeError("B1 bindings must precede selected parent imports")
    from balanced_k4_20261115 import overlay,mixed_overlay,ragged_overlay,ragged_policy,binding
    from balanced_k4_20261115 import policy,cohort_policy
    from mixed_packet_20261114 import policy as packet_policy,overlay as packet_overlay
    from balanced_k4_packet_20261115 import mixed_overlay as final_packet
    from workspace_reuse_20261114 import moe_gather
    if (overlay._STATE is not None or overlay._MANAGERS or mixed_overlay._STATE is not None
            or ragged_overlay._STATE is not None or final_packet._STATE is not None
            or packet_overlay._STATE is not None or moe_gather._installed or moe_gather._pool is not None):
        raise RuntimeError("Fresh uninitialized B1 process required")
    mutations=[
      (overlay,"eligible",[("(sch.max_num_seqs,sch.max_num_batched_tokens)==(32,8576)",
                            "(sch.max_num_seqs,sch.max_num_batched_tokens)==(32,4288)",1)]),
      (mixed_overlay,"install_worker",[("(4, 1, 1, 32, 8576)","(4, 1, 1, 32, 4288)",1),
                                       ("seq32 budget8576","seq32 budget4288",1)]),
      (ragged_policy,"plan",[("n>8576","n>4288",1),("0..8576","0..4288",1)]),
      (binding,"install",[("8576","4288",4)]),
      (cohort_policy,"choose_cohort",[("token_budget=8576","token_budget=4288",1)]),
      (policy,"choose_cohort",[("token_budget=8576","token_budget=4288",1)]),
      (policy,"admission_quota",[("token_budget=8576","token_budget=4288",1)]),
    ]
    prepared=[(m,n,*compile_exact(m,n,r)) for m,n,r in mutations]
    installer=make_gather_installer(moe_gather.install,moe_gather)
    # All raw source hashes, anchors and uninitialized-state gates precede mutation.
    for m,n,fn,_ in prepared: setattr(m,n,fn)
    overlay.PROFILE=PROFILE
    ragged_overlay.plan=ragged_policy.plan
    policy.capacity_choose=cohort_policy.choose_cohort
    packet_policy.MAX_LOCAL_ROWS=LOCAL_ROWS
    packet_policy.MAX_GLOBAL_ROWS=GLOBAL_ROWS
    packet_overlay.MAX_GLOBAL_ROWS=GLOBAL_ROWS
    final_packet.MAX_GLOBAL_ROWS=GLOBAL_ROWS
    moe_gather.install=installer
    existing=sys.modules.get("balanced_k4_20261115.base_scheduler")
    if existing is not None: install_scheduler_bindings(existing)
    _STATE=dict(profile=PROFILE,local_rows=LOCAL_ROWS,global_rows=GLOBAL_ROWS,
        cohort_capacity=1,max_num_seqs=32,speculative_tokens=4,target_query_bound=5,
        max_target_decode_rows=160,max_whole_prefill_rows=4096,num_dbo_lanes=2,
        cohort_max_wait_ms=30000,min_positive_quota=True,
        transforms=[e for _,_,_,e in prepared],
        source_manifest_sha256=hashlib.sha256((HERE/"source-manifest.json").read_bytes()).hexdigest(),
        source_files=len(manifest["files"]),GPU_qualified=False,
        model_math="unchanged; native scheduler/payload/math sources retained",
        gather_capacity_rows=GLOBAL_ROWS,gather_cache_bytes=1024**3)
    return _STATE

def install_scheduler_bindings(module):
    global _SCHEDULER_STATE
    from balanced_k4_20261115 import overlay
    cls=module.WholePrefillScheduler
    if _SCHEDULER_STATE is not None:
        if cls.__init__ is not _SCHEDULER_STATE["fn"]:
            raise RuntimeError("B1 scheduler initializer identity changed")
        module.eligible=overlay.eligible
        return _SCHEDULER_STATE["evidence"]
    if getattr(cls.__init__,"_c64_prefill_one_profile",None):
        raise RuntimeError("Conflicting scheduler initializer")
    fn,evidence=compile_exact(module,"__init__",[
       ("super().__init__(*args,**kwargs)","AsyncScheduler.__init__(self,*args,**kwargs)",1),
       ("self.max_num_scheduled_tokens != 8576","self.max_num_scheduled_tokens != 4288",1),
       ("token8576 seq32","token4288 seq32",1),
       ('Path("/home/zoujiarui/aiinfra/'+'task4/runtime/cache")',
        'Path(_c64_prefill_one_cache_root)',1)],cls="WholePrefillScheduler")
    module._c64_prefill_one_cache_root=HERE.parents[2]/"runtime/cache"
    module.eligible=overlay.eligible
    cls.__init__=fn
    _SCHEDULER_STATE=dict(fn=fn,evidence=evidence)
    return evidence

def assert_bindings():
    from balanced_k4_20261115 import overlay,ragged_overlay,ragged_policy,policy,cohort_policy,binding,mixed_overlay
    from mixed_packet_20261114 import policy as packet_policy,overlay as packet_overlay
    from balanced_k4_packet_20261115 import mixed_overlay as final_packet
    from workspace_reuse_20261114 import moe_gather
    if _STATE is None or ragged_overlay.plan is not ragged_policy.plan or policy.capacity_choose is not cohort_policy.choose_cohort:
        raise RuntimeError("B1 imported-by-value policy binding drift")
    if (packet_policy.MAX_LOCAL_ROWS,packet_policy.MAX_GLOBAL_ROWS,packet_overlay.MAX_GLOBAL_ROWS,
        final_packet.MAX_GLOBAL_ROWS)!=(LOCAL_ROWS,GLOBAL_ROWS,GLOBAL_ROWS,GLOBAL_ROWS):
        raise RuntimeError("B1 packet capacity mismatch")
    if getattr(moe_gather.install,"_c64_prefill_one_profile",None)!=PROFILE:
        raise RuntimeError("B1 gather installer identity drift")
    for m,n in [(overlay,"eligible"),(mixed_overlay,"install_worker"),(ragged_policy,"plan"),
                (binding,"install"),(policy,"choose_cohort"),(policy,"admission_quota"),
                (cohort_policy,"choose_cohort")]:
        if getattr(getattr(m,n),"_c64_prefill_one_profile",None)!=PROFILE:
            raise RuntimeError("B1 transformed function identity drift: "+n)
    scheduler=sys.modules.get("balanced_k4_20261115.base_scheduler")
    if scheduler is not None and (scheduler.eligible is not overlay.eligible or
            getattr(scheduler.WholePrefillScheduler.__init__,"_c64_prefill_one_profile",None)!=PROFILE):
        raise RuntimeError("B1 scheduler captured stale eligibility/guard")
    return True

def status():
    return dict(profile=_STATE,scheduler=None if _SCHEDULER_STATE is None else _SCHEDULER_STATE["evidence"],
                gather_installations=list(_GATHER_CALLS),GPU_qualified=False)

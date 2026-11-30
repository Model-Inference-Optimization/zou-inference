"""Fresh-process capacity extension; model and parallel semantics unchanged."""
from pathlib import Path
import ast,functools,hashlib,json
ROOT=Path("/home/zoujiarui/aiinfra/task4/runtime/patches")
CAPACITY=8448
def recompile(module,name,old,new):
    path=Path(module.__file__)
    source=path.read_text()
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    text="\n".join(source.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    if text.count(old)!=1:raise RuntimeError("Capacity anchor drift: "+name)
    scope={}
    exec(compile("from __future__ import annotations\n"+text.replace(old,new,1),
                 str(path)+"::task3-capacity8448","exec"),module.__dict__,scope)
    return functools.update_wrapper(scope[name],getattr(module,name))
def eligible(config):
    from nonadaptive_varlen_20261114 import overlay
    if not getattr(overlay.eligible,"_task3_capacity8448",False):
        fn=recompile(overlay,"eligible","(32,8192)","(32,8448)")
        fn._task3_capacity8448=True
        overlay.eligible=fn
    return overlay.eligible(config)
def install():
    from nonadaptive_varlen_20261114 import overlay as varlen
    from mixed_consensus_20261114 import overlay as mixed
    from structural_combo_20261114 import extension as structural
    from ragged_pipeline_20261114 import overlay as ragged
    from ragged_pipeline_20261114.policy import Plan
    from mixed_packet_20261114 import policy as packet_policy,overlay as packet
    if not getattr(varlen.eligible,"_task3_capacity8448",False):
        fn=recompile(varlen,"eligible","(32,8192)","(32,8448)")
        fn._task3_capacity8448=True;varlen.eligible=fn
    structural.install_mixed=recompile(mixed,"install_worker","(4, 1, 1, 32, 8192)","(4, 1, 1, 32, 8448)")
    def plan(counts,num_lanes,allowed=True):
        counts=tuple(int(n) for n in counts)
        if len(counts)!=4 or any(n<0 or n>CAPACITY for n in counts):
            raise ValueError("Expected four DP counts in 0..8448")
        if not allowed or num_lanes<2 or min(counts)<num_lanes:
            return Plan(False,counts,(),"native_unsplit")
        if max(counts)<=128:return Plan(False,counts,(),"decode_graph")
        lanes=tuple(tuple(n//num_lanes if i<num_lanes-1 else n-(num_lanes-1)*(n//num_lanes)
                          for n in counts) for i in range(num_lanes))
        assert all(sum(l[r] for l in lanes)==counts[r] for r in range(4))
        return Plan(True,counts,lanes,"ragged_eager")
    ragged.plan=plan
    packet_policy.MAX_LOCAL_ROWS=CAPACITY
    packet_policy.MAX_GLOBAL_ROWS=CAPACITY*4
    packet.MAX_GLOBAL_ROWS=CAPACITY*4
    return {"capacity":CAPACITY,"whole_prefill_limit":4096,"decode_graph":"unchanged",
            "gather_pool":"native allocation fallback above existing capacity",
            "source_changes":"process-local functions; no installed-source edits"}

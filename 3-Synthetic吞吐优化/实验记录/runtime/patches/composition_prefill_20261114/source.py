"""Compile only Scheduler.schedule; native state updates remain untouched."""
from __future__ import annotations
import ast,functools,hashlib,json,textwrap,__future__
from pathlib import Path
HERE=Path(__file__).resolve().parent
TASK=Path("/home/zoujiarui/aiinfra/task4")
V=TASK/"runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"
REL="v1/core/sched/scheduler.py"
REPLACEMENTS=[
("        token_budget = self.max_num_scheduled_tokens\n",
 "        _task3_plan = self._task3_planner.plan(self)\n"
 "        token_budget = _task3_plan.token_budget\n"),
("            num_new_tokens = min(\n                num_new_tokens, token_budget, input_budget - draft_slots\n            )\n",
 "            num_new_tokens = _task3_plan.limit(request, request.num_computed_tokens, num_new_tokens)\n"
 "            num_new_tokens = min(\n                num_new_tokens, token_budget, input_budget - draft_slots\n            )\n"),
("            num_scheduled_tokens[request_id] = num_new_tokens\n",
 "            num_scheduled_tokens[request_id] = num_new_tokens\n"
 "            _task3_plan.commit(request, request.num_computed_tokens, num_new_tokens)\n"),
("                    num_new_tokens = min(num_new_tokens, request_token_budget)\n",
 "                    num_new_tokens = _task3_plan.limit(request, num_computed_tokens, num_new_tokens)\n"
 "                    if num_new_tokens <= 0:\n"
 "                        break\n"
 "                    num_new_tokens = min(num_new_tokens, request_token_budget)\n"),
("                num_scheduled_tokens[request_id] = num_new_tokens\n",
 "                num_scheduled_tokens[request_id] = num_new_tokens\n"
 "                _task3_plan.commit(request, num_computed_tokens, num_new_tokens)\n"),
("                    preempted_reqs.append(preempted_req)\n",
 "                    preempted_reqs.append(preempted_req)\n"
 "                    _task3_plan.release(preempted_req.request_id)\n"),
("        return scheduler_output\n",
 "        self._task3_observe(_task3_plan, scheduler_output)\n"
 "        return scheduler_output\n"),
]
def verify_sources():
    pins=json.loads((HERE/"source-pins.json").read_text())
    for rel,digest in pins.items():
        p=TASK/rel if rel.startswith("runtime/") else V/rel
        if hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise RuntimeError("Dynamic prefill source drift: "+rel)
    return pins

def transformed(source):
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Scheduler")
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="schedule")
    fn="\n".join(source.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    original=fn
    # Full-line replacements avoid matching the more deeply indented waiting
    # assignment when applying the running-queue accounting anchor.
    for old,new in REPLACEMENTS:
        lines=fn.splitlines(keepends=True)
        matches=[i for i in range(len(lines))
                 if "".join(lines[i:i+len(old.splitlines())])==old]
        if len(matches)!=1:raise RuntimeError("Schedule anchor drift: "+repr(old))
        i=matches[0]
        fn="".join(lines[:i])+new+"".join(lines[i+len(old.splitlines()):])
    return textwrap.dedent(fn),textwrap.dedent(original)

def compile_schedule(original):
    verify_sources()
    text,_=transformed((V/REL).read_text())
    if original.__closure__:raise RuntimeError("Unexpected schedule class closure")
    ns={}
    exec(compile(text,str(HERE/"source.py")+":schedule","exec",
                 flags=__future__.annotations.compiler_flag,dont_inherit=True),
         original.__globals__,ns)
    return functools.update_wrapper(ns["schedule"],original)

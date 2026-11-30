"""Pinned native scheduler with complete short-prefill admission."""
from pathlib import Path
import __future__,functools
from phase_coord_20261114 import source as phase
HERE=Path(__file__).resolve().parent
REPLACEMENTS=[
("    self.current_step += 1\n",
 "    self.current_step += 1\n"
 "    _task3_remaining = {r.request_id: r.num_prompt_tokens-r.num_computed_tokens\n"
 "                        for r in self.running if r.is_prefill_chunk}\n"),
("        num_new_tokens = min(\n            num_new_tokens, token_budget, input_budget - draft_slots\n        )\n",
 "        if (request.is_prefill_chunk and 4 < num_new_tokens <= 4096\n"
 "                and num_new_tokens > min(token_budget, input_budget-draft_slots)):\n"
 "            self._task3_whole_stats['deferred_running_whole'] += 1\n"
 "            req_index += 1\n"
 "            continue\n"
 "        num_new_tokens = min(\n            num_new_tokens, token_budget, input_budget - draft_slots\n        )\n"),
("                num_new_tokens = min(num_new_tokens, request_token_budget)\n",
 "                _task3_remaining[request_id] = request.num_prompt_tokens-num_computed_tokens\n"
 "                if (num_computed_tokens < request.num_prompt_tokens\n"
 "                        and 4 < num_new_tokens <= 4096\n"
 "                        and num_new_tokens > request_token_budget):\n"
 "                    self._task3_whole_stats['deferred_waiting_whole'] += 1\n"
 "                    break\n"
 "                num_new_tokens = min(num_new_tokens, request_token_budget)\n"),
("    return scheduler_output\n",
 "    self._task3_observe_whole(scheduler_output, _task3_remaining)\n"
 "    return scheduler_output\n")
]
def transformed():
    text,original=phase.transformed()
    for old,new in REPLACEMENTS:
        if text.count(old)!=1:raise RuntimeError("Whole prefill scheduler anchor drift: "+repr(old))
        text=text.replace(old,new,1)
    return text,original
def compile_schedule(original):
    text,_=transformed();scope={}
    exec(compile(text,str(HERE/"source.py")+":schedule","exec",
                 flags=__future__.annotations.compiler_flag,dont_inherit=True),
         original.__globals__,scope)
    return functools.update_wrapper(scope["schedule"],original)
def verify_sources():return phase.verify_sources()

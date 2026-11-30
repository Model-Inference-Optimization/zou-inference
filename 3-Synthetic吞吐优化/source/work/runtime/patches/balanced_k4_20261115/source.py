"""SOTA whole-suffix schedule with K4 query classification."""
from pathlib import Path
import __future__,functools
from balanced_cohort_20261115 import source as baseline
from phase_coord_20261114.source import verify_sources
HERE=Path(__file__).resolve().parent
def transformed():
    text,original=baseline.transformed()
    changes=[
        ("request.is_prefill_chunk and 4 < num_new_tokens <= 4096",
         "request.is_prefill_chunk and 5 < num_new_tokens <= 4096",1),
        ("and 4 < num_new_tokens <= 4096",
         "and 5 < num_new_tokens <= 4096",1),
        ("request.num_prompt_tokens - num_computed_tokens > 4",
         "request.num_prompt_tokens - num_computed_tokens > 5",2)]
    for a,b,n in changes:
        if text.count(a)!=n:raise RuntimeError("K4 schedule source anchor drift: "+repr(a))
        text=text.replace(a,b)
    return text,original
def compile_schedule(original):
    text,_=transformed();scope={}
    exec(compile(text,str(HERE/"source.py")+":schedule","exec",
                 flags=__future__.annotations.compiler_flag,dont_inherit=True),
         original.__globals__,scope)
    return functools.update_wrapper(scope["schedule"],original)

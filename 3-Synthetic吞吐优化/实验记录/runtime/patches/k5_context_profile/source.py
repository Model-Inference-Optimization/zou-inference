"""Compile the selected K4 schedule with only three exact q5-to-q6 anchors."""
from pathlib import Path
import __future__,functools,hashlib
from balanced_k4_20261115 import source as base
HERE=Path(__file__).resolve().parent
def transformed():
    text,original=base.transformed()
    edits=[
        ("request.is_prefill_chunk and 5 < num_new_tokens <= 4096",
         "request.is_prefill_chunk and 6 < num_new_tokens <= 4096",1),
        ("and 5 < num_new_tokens <= 4096",
         "and 6 < num_new_tokens <= 4096",1),
        ("request.num_prompt_tokens - num_computed_tokens > 5",
         "request.num_prompt_tokens - num_computed_tokens > 6",2)]
    # Apply longest expression first; the shorter one then has one remaining match.
    for old,new,count in edits:
        if text.count(old)!=count:
            raise RuntimeError("K5 scheduler anchor drift: "+repr(old))
        text=text.replace(old,new)
    return text,original
def compile_schedule(original):
    text,_=transformed()
    if original.__closure__:
        raise RuntimeError("Unexpected native schedule closure")
    scope={}
    exec(compile(text,str(HERE/"source.py")+":schedule","exec",
                 flags=__future__.annotations.compiler_flag,dont_inherit=True),
         original.__globals__,scope)
    return functools.update_wrapper(scope["schedule"],original)

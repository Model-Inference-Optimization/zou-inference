"""Pinned native schedule transformation; no composition planner or budgeting."""
from __future__ import annotations
import __future__
import ast
import functools
import hashlib
import json
from pathlib import Path
import textwrap

HERE = Path(__file__).resolve().parent
V = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")
REL = "v1/core/sched/scheduler.py"
OLD = """    defer_prefills = (
        throttle_prefills and not self.prefill_capacity_bound
    ) and any(not r.is_prefill_chunk for r in self.running)
"""
NEW = """    defer_prefills = (
        self._task3_phase_defer
        or (throttle_prefills and not self.prefill_capacity_bound)
    ) and any(not r.is_prefill_chunk for r in self.running)
"""

def verify_sources():
    pins = json.loads((HERE/"source-pins.json").read_text())
    for rel, digest in pins.items():
        if hashlib.sha256((V/rel).read_bytes()).hexdigest() != digest:
            raise RuntimeError("native phase source drift: "+rel)
    return pins

def transformed():
    verify_sources()
    raw = (V/REL).read_text()
    tree = ast.parse(raw)
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="Scheduler")
    node = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="schedule")
    text = textwrap.dedent("\n".join(raw.splitlines()[node.lineno-1:node.end_lineno])+"\n")
    if text.count(OLD) != 1:
        raise RuntimeError("native prefill balancing anchor changed")
    return text.replace(OLD, NEW, 1), text

def compile_schedule(original):
    text, _ = transformed()
    scope = {}
    exec(compile(text, str(HERE/"source.py")+":schedule", "exec",
                 flags=__future__.annotations.compiler_flag, dont_inherit=True),
         original.__globals__, scope)
    return functools.update_wrapper(scope["schedule"], original)

"""Keep short prefills intact across tokenization and chat-template overhead."""
import __future__,functools
from vllm.v1.core.sched.scheduler import Scheduler
from balanced_k4_20261115.scheduler import BalancedK4Scheduler
from balanced_k4_20261115.source import transformed
def make_schedule():
    text,_=transformed()
    old="5 < num_new_tokens <= 4096"
    assert text.count(old)==2, "Short-prefill gate source drift"
    text=text.replace(old,"5 < num_new_tokens <= 4352")
    ns={}
    exec(compile(text,__file__+":schedule","exec",flags=__future__.annotations.compiler_flag,dont_inherit=True),Scheduler.schedule.__globals__,ns)
    return functools.update_wrapper(ns["schedule"],Scheduler.schedule)
class SynWholePrefillScheduler(BalancedK4Scheduler):
    schedule=make_schedule()

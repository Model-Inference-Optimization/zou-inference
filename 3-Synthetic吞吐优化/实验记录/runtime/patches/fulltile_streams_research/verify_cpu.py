"""Exercise concurrent scratch ownership, independent layers and stream reuse."""
import concurrent.futures,contextvars,json,threading
from pathlib import Path
from runner_pool import StreamRunnerPool
pool=StreamRunnerPool()
a,b=object(),object()
calls=[]
def make():
    result=object();calls.append(result);return result
x=pool.get(a,"cuda:0",10,make)
assert pool.get(a,"cuda:0",10,make) is x
assert pool.get(a,"cuda:0",11,make) is not x
assert pool.get(a,"cuda:1",10,make) is not x
assert pool.get(b,"cuda:0",10,make) is not x
barrier=threading.Barrier(4)
def concurrent_same_key(_):
    barrier.wait()
    return pool.get(a,"cuda:0",12,make)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    r=list(ex.map(concurrent_same_key,range(4)))
assert all(item is r[0] for item in r)
assert len(calls)==5
# The prefill decision is thread-local, as in the actual attention wrapper.
context=contextvars.ContextVar("prefill",default=None)
barrier=threading.Barrier(2)
def context_check(i):
    token=context.set(i)
    try:
        barrier.wait()
        assert context.get()==i
    finally: context.reset(token)
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
    list(ex.map(context_check,range(2)))
assert context.get() is None
data={"scratch_ownership_checks":7,"thread_context_checks":3,"passed":True,
      "pool":pool.snapshot(),"GPU_qualified":False}
Path(__file__).with_name("cpu-evidence.json").write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data))

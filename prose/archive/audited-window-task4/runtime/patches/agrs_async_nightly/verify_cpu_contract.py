"""CPU-only stream-order and ownership contract; no torch/vLLM imports."""
from __future__ import annotations
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest


def module():
    name="task3_agrs_cpu_"+str(len(sys.modules))
    spec=importlib.util.spec_from_file_location(name,Path(__file__).with_name("agrs_async_nightly.py"))
    m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m)
    return m


class Stream:
    def __init__(self,name,env):self.name,self.env=name,env
    def wait_event(self,e):self.env.log.append(("wait",self.name,e.i))


class Event:
    def __init__(self,env):self.env=env;self.i=env.count;env.count+=1;self.complete=False
    def record(self,s):self.env.log.append(("record",s.name,self.i))
    def query(self):self.env.log.append(("query",self.i));return self.complete


class Tensor:
    is_cuda=True
    def __init__(self,env,name="x"):self.env,self.name=env,name
    def record_stream(self,s):self.env.log.append(("lifetime",self.name,s.name))


def runtime(m,dbo=True):
    import threading
    e=NS(log=[],count=0,capturing=False,device="cuda")
    e.compute=Stream("compute",e);e.comm=Stream("comm",e);e.current=e.compute
    def switch(s):e.current=s;e.log.append(("switch",s.name))
    class Context:
        def __init__(self,s):self.s=s
        def __enter__(self):self.old=e.current;switch(self.s)
        def __exit__(self,*a):switch(self.old)
    ub=NS(dbo_enabled=lambda:dbo,_THREAD_ID_TO_CONTEXT={threading.get_ident():0},
          _CURRENT_CONTEXTS=[NS(compute_stream=e.compute),NS(compute_stream=e.compute)],_NUM_UBATCHES=2,
          dbo_switch_to_comm=lambda:switch(e.comm),dbo_switch_to_compute=lambda:switch(e.compute))
    m._B=NS(torch=NS(Tensor=Tensor,cuda=NS(Event=lambda:Event(e),Stream=lambda device:e.comm,
             stream=lambda s:Context(s),is_current_stream_capturing=lambda:e.capturing)),
             ub=ub,current_stream=lambda:e.current)
    return e


class Contracts(unittest.TestCase):
    def test_inert(self):
        before=set(sys.modules);m=module();self.assertIsNone(m._B)
        self.assertFalse(any(x=="torch" or x.startswith("vllm") for x in set(sys.modules)-before))

    def test_dependency_and_no_double_handoff(self):
        for dbo in (True,False):
            m=module();e=runtime(m,dbo);x=Tensor(e)
            def operation():e.log.append(("collective",e.current.name));return x
            receipt=m._enqueue(operation,(x,),e.device)
            self.assertEqual(e.current,e.compute)
            self.assertLess(e.log.index(("wait","comm",receipt.ready.i)),e.log.index(("collective","comm")))
            self.assertLess(e.log.index(("collective","comm")),e.log.index(("record","comm",receipt.done.i)))
            self.assertNotIn(("wait","compute",receipt.done.i),e.log)
            self.assertIs(receipt.receive(),x);receipt.hook()
            self.assertEqual(e.log.count(("wait","compute",receipt.done.i)),1)
            self.assertIn(("lifetime","x","comm"),e.log)
            self.assertIn(("lifetime","x","compute"),e.log)

    def test_peer_hook_does_not_serialize_peer_compute(self):
        m=module();e=runtime(m);r=m._enqueue(lambda:None,(),e.device)
        hook,receive=m._callbacks(r)
        hook()
        self.assertFalse(r.joined)
        self.assertNotIn(("wait","compute",r.done.i),e.log)
        receive()
        self.assertTrue(r.joined)
        self.assertEqual(e.log.count(("wait","compute",r.done.i)),1)

    def test_peer_exit_no_hook(self):
        m=module();e=runtime(m);r=m._enqueue(lambda:None,(),e.device)
        m._B.ub._CURRENT_CONTEXTS[1]=None
        hook,recv=m._callbacks(r);self.assertIsNone(hook);recv();self.assertTrue(r.joined)

    def test_exception_restores_compute(self):
        m=module();e=runtime(m)
        def op():raise ValueError("test")
        with self.assertRaises(ValueError):m._enqueue(op,(),e.device)
        self.assertIs(e.current,e.compute)

    def test_capture_requires_fallback(self):
        m=module();e=runtime(m);e.capturing=True
        with self.assertRaises(RuntimeError):m._enqueue(lambda:None,(),e.device)
        self.assertEqual(e.count,0)

    def test_capture_never_queries_or_waits_eager_event(self):
        m=module();e=runtime(m);resources={}
        def resource(key,fn):
            if key not in resources:resources[key]=fn()
            return resources[key]
        m._B.current_workspace_manager=lambda:NS(get_persistent_resource=resource)
        m._B.torch.empty=lambda *a,**kw:Tensor(e)
        eager=m._combine_storage((32,256),"bf16","cuda",128)
        done=Event(e);eager.last_done=done
        e.capturing=True;e.log.clear()
        graph=m._combine_storage((32,256),"bf16","cuda",128)
        self.assertIsNot(graph,eager)
        self.assertIsNot(graph.tensor,eager.tensor)
        self.assertIs(eager.last_done,done)
        self.assertEqual(e.log,[])
        self.assertIsNone(graph.last_done)
        self.assertIs(graph,m._combine_storage((64,256),"bf16","cuda",128))
        # Returning to eager still joins the unfinished asynchronous read.
        e.capturing=False
        self.assertIs(eager,m._combine_storage((32,256),"bf16","cuda",128))
        self.assertEqual(e.log,[("wait","compute",done.i)])

    def test_graph_eager_graph_event_lifetime(self):
        m=module();e=runtime(m);resources={}
        def resource(key,fn):
            if key not in resources:resources[key]=fn()
            return resources[key]
        m._B.current_workspace_manager=lambda:NS(get_persistent_resource=resource)
        m._B.torch.empty=lambda *a,**kw:Tensor(e)
        graph=None
        for _ in range(3):
            e.capturing=False
            eager=m._combine_storage((64,256),"bf16","cuda",128)
            done=Event(e);eager.last_done=done
            e.capturing=True;e.log.clear()
            current=m._combine_storage((64,256),"bf16","cuda",128)
            if graph is not None:self.assertIs(current,graph)
            graph=current
            self.assertIsNone(graph.last_done)
            self.assertIs(eager.last_done,done)
            self.assertEqual(e.log,[])
        self.assertEqual(len(resources),2)
        # An invariant violation must fail before any illegal CUDA API call.
        graph.last_done=Event(e)
        with self.assertRaisesRegex(RuntimeError,"cannot own an eager event"):
            m._combine_storage((64,256),"bf16","cuda",128)
        self.assertEqual(e.log,[])

    def test_shared_storage_is_partitioned_and_waits(self):
        m=module();e=runtime(m);resources={};e.owner=(0,0)
        class FakeTensor:
            pass
        def factory(shape,**kw):
            x=FakeTensor();x.shape=shape;return x
        def resource(key,fn):
            compound=(e.owner,key)
            if compound not in resources:resources[compound]=fn()
            return resources[compound]
        m._B.torch.empty=factory
        m._B.current_workspace_manager=lambda:NS(get_persistent_resource=resource)
        m._B.get_current_vllm_config=lambda:NS(scheduler_config=NS(max_num_batched_tokens=128,max_num_scheduled_tokens=160),parallel_config=NS(data_parallel_size=4))
        a=m._combine_storage((128,4096),"bf16","cuda")
        self.assertEqual(a.tensor.shape,(640,4096))
        self.assertIs(a,m._combine_storage((64,4096),"bf16","cuda"))
        for owner in ((1,0),(0,1)):
            e.owner=owner
            self.assertIsNot(a,m._combine_storage((128,4096),"bf16","cuda"))
        e.owner=(0,0);a.last_done=Event(e)
        m._combine_storage((128,4096),"bf16","cuda")
        self.assertIn(("wait","compute",a.last_done.i),e.log)
        self.assertIs(a,m._combine_storage((640,4096),"bf16","cuda"))
        with self.assertRaises(ValueError):m._combine_storage((641,4096),"bf16","cuda")


if __name__=="__main__":unittest.main(verbosity=2)

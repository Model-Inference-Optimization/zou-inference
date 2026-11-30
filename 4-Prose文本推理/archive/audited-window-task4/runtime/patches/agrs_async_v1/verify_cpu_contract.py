"""CPU-only event/receiver contract checks; never import torch or vLLM.

These checks validate the overlay's scheduling/ownership API only. They do not
establish CUDA/NCCL numerical correctness, real overlap, or inference accuracy.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import weakref
import gc


def load_overlay():
    name = f"task3_agrs_cpu_test_{id(object())}"
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name("agrs_async_v1.py")
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class Device:
    type = "cuda"


class Tensor:
    is_cuda = True

    def __init__(self, name, env):
        self.name = name
        self.env = env
        self.device = env.device

    def record_stream(self, stream):
        self.env.log.append(("lifetime", self.name, stream.name))


class Event:
    def __init__(self, env):
        self.env = env
        self.id = env.event_count
        env.event_count += 1

    def record(self, stream):
        self.env.log.append(("record", self.id, stream.name))


class Stream:
    def __init__(self, name, env):
        self.name, self.env = name, env

    def wait_event(self, event):
        self.env.log.append(("wait", self.name, event.id))


class StreamContext:
    def __init__(self, stream, env):
        self.stream, self.env = stream, env

    def __enter__(self):
        self.previous = self.env.current
        self.env.current = self.stream

    def __exit__(self, *args):
        self.env.current = self.previous


def fake_runtime(module, dbo=False):
    env = SimpleNamespace(log=[], event_count=0, capturing=False, device=Device())
    env.compute, env.comm = Stream("compute", env), Stream("dbo_comm", env)
    env.current = env.compute

    def new_stream(device):
        env.log.append(("new_stream",))
        return Stream("background_comm", env)

    def switch(name):
        env.log.append(("switch", name))
        env.current = env.comm if name == "comm" else env.compute

    class Manager:
        pass

    module._BINDINGS = SimpleNamespace(
        torch=SimpleNamespace(
            Tensor=Tensor,
            cuda=SimpleNamespace(
                Event=lambda: Event(env), Stream=new_stream,
                stream=lambda s: StreamContext(s, env),
                is_current_stream_capturing=lambda: env.capturing,
            ),
        ),
        current_stream=lambda: env.current,
        ubatching=SimpleNamespace(
            dbo_enabled=lambda: dbo,
            dbo_switch_to_comm=lambda: switch("comm"),
            dbo_switch_to_compute=lambda: switch("compute"),
        ),
        AgRsAll2AllManager=Manager,
        get_ep_group=lambda: SimpleNamespace(
            device_communicator=SimpleNamespace(all2all_manager=Manager())
        ),
    )
    return env


class ContractTests(unittest.TestCase):
    def test_import_is_inert(self):
        before = set(sys.modules)
        module = load_overlay()
        self.assertIsNone(module._BINDINGS)
        self.assertFalse(any(x == "torch" or x.startswith("vllm") for x in set(sys.modules) - before))

    def test_non_dbo_dependency_edges_and_identity(self):
        module = load_overlay()
        env = fake_runtime(module)
        source, result = Tensor("source", env), Tensor("result", env)

        def operation():
            env.log.append(("operation", env.current.name))
            return (result, None)

        receipt = module._enqueue(operation, (source,), env.device)
        self.assertIs(env.current, env.compute)
        self.assertEqual(env.log[0], ("record", receipt.producer_ready.id, "compute"))
        self.assertLess(
            env.log.index(("wait", "background_comm", receipt.producer_ready.id)),
            env.log.index(("operation", "background_comm")),
        )
        self.assertLess(
            env.log.index(("operation", "background_comm")),
            env.log.index(("record", receipt.communication_done.id, "background_comm")),
        )
        self.assertNotIn(("wait", "compute", receipt.communication_done.id), env.log)
        receipt.hook()
        self.assertIs(receipt.receive(), receipt.result)
        self.assertIs(receipt.receive()[0], result)
        self.assertEqual(env.log.count(("wait", "compute", receipt.communication_done.id)), 1)
        self.assertIn(("lifetime", "source", "background_comm"), env.log)
        self.assertIn(("lifetime", "result", "compute"), env.log)

    def test_dbo_uses_native_comm_and_restores_compute(self):
        module = load_overlay()
        env = fake_runtime(module, dbo=True)
        receipt = module._enqueue(lambda: env.current.name, (), env.device)
        self.assertEqual(receipt.receive(), "dbo_comm")
        self.assertIs(env.current, env.compute)
        self.assertNotIn(("new_stream",), env.log)
        self.assertIn(("switch", "comm"), env.log)
        self.assertIn(("switch", "compute"), env.log)

    def test_failure_restores_stream_and_propagates(self):
        for dbo in (False, True):
            module = load_overlay()
            env = fake_runtime(module, dbo=dbo)

            def fail():
                raise ValueError("delegate failure must remain visible")

            with self.assertRaisesRegex(ValueError, "delegate failure"):
                module._enqueue(fail, (), env.device)
            self.assertIs(env.current, env.compute)

    def test_capture_is_explicit_and_requires_prewarm(self):
        module = load_overlay()
        env = fake_runtime(module)
        env.capturing = True
        with self.assertRaisesRegex(RuntimeError, "unvalidated"):
            module._enqueue(lambda: None, (), env.device)
        self.assertEqual(env.event_count, 0)
        module._ALLOW_CUDA_GRAPH = True
        with self.assertRaisesRegex(RuntimeError, "prewarm"):
            module._enqueue(lambda: None, (), env.device)
        env.capturing = False
        module._enqueue(lambda: None, (), env.device).receive()
        env.capturing = True
        module._enqueue(lambda: None, (), env.device).receive()

    def test_each_microbatch_has_distinct_receipt(self):
        module = load_overlay()
        env = fake_runtime(module, dbo=True)
        first = module._enqueue(lambda: "ubatch0", (), env.device)
        second = module._enqueue(lambda: "ubatch1", (), env.device)
        self.assertIsNot(first.communication_done, second.communication_done)
        second.hook()
        first.hook()
        self.assertEqual(first.receive(), "ubatch0")
        self.assertEqual(second.receive(), "ubatch1")
        for receipt in (first, second):
            self.assertEqual(env.log.count(("wait", "compute", receipt.communication_done.id)), 1)

    def test_callbacks_retain_inputs(self):
        module = load_overlay()
        env = fake_runtime(module)
        source = Tensor("source", env)
        ref = weakref.ref(source)
        receipt = module._enqueue(lambda: None, [source], env.device)
        del source
        gc.collect()
        self.assertIsNotNone(ref())
        receipt.receive()
        del receipt
        gc.collect()
        self.assertIsNone(ref())

    def test_wrappers_delegate_prepare_and_finalize_unchanged(self):
        module = load_overlay()
        env = fake_runtime(module, dbo=True)
        a1, weights, ids, out = [Tensor(x, env) for x in ("a1", "weights", "ids", "out")]
        owner, quant, reducer, expert_map = object(), object(), object(), object()
        calls, result = [], (a1, None, None, ids, weights)

        def prepare(*args, **kwargs):
            calls.append(("prepare", args, kwargs))
            return result

        def finalize(*args, **kwargs):
            calls.append(("finalize", args, kwargs))

        module._ORIGINAL_PREPARE, module._ORIGINAL_FINALIZE = prepare, finalize
        hook, receive = module._prepare_async(owner, a1, weights, ids, 256, expert_map, False, quant, True)
        hook()
        self.assertIs(receive(), result)
        self.assertEqual(calls[-1], ("prepare", (owner, a1, weights, ids, 256, expert_map, False, quant), {"defer_input_quant": True}))
        hook, receive = module._finalize_async(owner, out, a1, weights, ids, False, reducer)
        self.assertIsNone(receive())
        hook()
        self.assertEqual(calls[-1], ("finalize", (owner, out, a1, weights, ids, False, reducer), {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)

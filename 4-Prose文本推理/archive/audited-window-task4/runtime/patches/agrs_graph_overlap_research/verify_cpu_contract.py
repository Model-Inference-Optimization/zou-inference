"""CPU-only dependency and payload contracts. Does not import torch or use GPUs."""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "agrs_async_nightly"

def load(path, prefix):
    name = prefix + str(len(sys.modules))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

contracts = load(BASE / "verify_cpu_contract.py", "agrs_base_contract_")
candidate = load(HERE / "graph_overlap.py", "agrs_graph_candidate_")

class Tensor(contracts.Tensor):
    def __init__(self, env, name, shape=(32, 256), dtype="bf16"):
        super().__init__(env, name)
        self.shape, self.dtype, self.device = shape, dtype, "cuda"
    def __getitem__(self, index): return self
    def numel(self): return 256

def setup(fp8=False, gate=True):
    overlay = contracts.module()
    env = contracts.runtime(overlay)
    env.capturing = True
    env.previous = []
    env.resources = {}
    def previous_prepare(*args):
        env.previous.append("prepare")
        return "previous-prepare"
    def previous_finalize(*args):
        env.previous.append("finalize")
        return "previous-finalize"
    class Delegate: pass
    class Reducer:
        def apply(self, **kw):
            env.log.append(("reduce", env.current.name))
            return kw["output"]
    def resource(key, fn):
        compound = (env.owner, key)
        if compound not in env.resources: env.resources[compound] = fn()
        return env.resources[compound]
    env.owner = (0, 0)
    overlay._B.current_workspace_manager = lambda: NS(get_persistent_resource=resource)
    overlay._B.torch.empty = lambda shape, **kw: Tensor(env, "combine", shape)
    overlay._B.naive = NS(
        _quantize_and_setup_dispatch=lambda a, config, defer: (a, None, "original-scale"),
        _unwrap_scale_and_prepare_for_moe=lambda scale, config: scale[0],
        TopKWeightAndReduceDelegate=Delegate,
        TopKWeightAndReduceContiguous=Reducer)
    def dispatch(payload, weights, ids, **kw):
        env.log.append(("dispatch", env.current.name, payload.name))
        extras = kw["extra_tensors"]
        result = (payload, weights, ids)
        return result if extras is None else (*result, extras)
    def combine(payload, output, **kw):
        env.log.append(("combine", env.current.name))
        return output
    overlay._ensure_agrs = lambda obj: NS(dispatch=dispatch, combine_into_output=combine)
    kwargs = {}
    if fp8:
        def quantize(a):
            env.log.append(("quantize", env.current.name))
            return Tensor(env, "fp8"), Tensor(env, "scale")
        kwargs = dict(quantize=quantize,
            dispatch_gate=lambda mapping, rows: gate and rows == 128,
            get_forward_context=lambda: NS(dp_metadata=NS(
                get_chunk_sizes_across_dp_rank=lambda: [32] * 4)))
    adapter = candidate.GraphOverlap(overlay, previous_prepare, previous_finalize, **kwargs)
    env.instance = NS(_lora_context=None, is_sequence_parallel=False,
                      _task3_agrs_capacity_rows=128)
    env.a = Tensor(env, "activation")
    env.weights = Tensor(env, "weights", (32, 8))
    env.ids = Tensor(env, "ids", (32, 8), "int32")
    env.map = Tensor(env, "map", (256,), "int32")
    env.reducer = Reducer()
    return adapter, overlay, env

def prepare(a, e, defer=True):
    return a.prepare(e.instance, e.a, e.weights, e.ids, 256, e.map, False, None, defer)

def finalize(a, e):
    return a.finalize(e.instance, Tensor(e, "output"), Tensor(e, "expert"),
                      e.weights, e.ids, False, e.reducer)

class GraphContracts(unittest.TestCase):
    def test_import_is_inert(self):
        before = set(sys.modules)
        load(HERE / "graph_overlap.py", "graph_inert_")
        self.assertFalse(any(n == "torch" or n.startswith("vllm")
                             for n in set(sys.modules) - before))

    def test_capture_forks_and_own_receiver_joins(self):
        a, o, e = setup()
        hook, receive = prepare(a, e)
        self.assertIsNotNone(hook)
        self.assertEqual(e.previous, [])
        self.assertEqual(e.current, e.compute)
        self.assertLess(e.log.index(("record", "compute", 0)),
                        e.log.index(("wait", "comm", 0)))
        self.assertLess(e.log.index(("wait", "comm", 0)),
                        e.log.index(("dispatch", "comm", "activation")))
        hook()
        self.assertNotIn(("wait", "compute", 1), e.log)
        result = receive()
        receive()
        self.assertIs(result[0], e.a)
        self.assertEqual(result[1], "original-scale")
        self.assertEqual(e.log.count(("wait", "compute", 1)), 1)
        self.assertNotIn(("query", 0), e.log)

    def test_eager_and_no_dbo_remain_original(self):
        a, o, e = setup(fp8=True)
        e.capturing = False
        self.assertEqual(prepare(a, e), "previous-prepare")
        self.assertEqual(finalize(a, e), "previous-finalize")
        e.capturing = True
        o._B.ub.dbo_enabled = lambda: False
        self.assertEqual(prepare(a, e), "previous-prepare")
        self.assertEqual(finalize(a, e), "previous-finalize")
        self.assertEqual(e.count, 0)
        self.assertEqual(e.log, [])

    def test_fp8_uses_same_async_capture_path(self):
        a, o, e = setup(fp8=True)
        hook, receive = prepare(a, e)
        self.assertIsNotNone(hook)
        self.assertIn(("quantize", "compute"), e.log)
        self.assertIn(("dispatch", "comm", "fp8"), e.log)
        self.assertEqual(e.previous, [])
        result = receive()
        self.assertEqual((result[0].name, result[1].name), ("fp8", "scale"))

    def test_fp8_gate_falls_back_before_quantization(self):
        a, o, e = setup(fp8=True, gate=False)
        hook, receive = prepare(a, e)
        self.assertIsNotNone(hook)
        self.assertNotIn(("quantize", "compute"), e.log)
        self.assertIn(("dispatch", "comm", "activation"), e.log)
        self.assertIs(receive()[0], e.a)

    def test_graph_buffer_never_reuses_eager_event(self):
        a, o, e = setup()
        e.capturing = False
        eager = o._combine_storage((32,256), "bf16", "cuda", 128)
        eager.last_done = contracts.Event(e)
        eager_id = eager.last_done.i
        e.capturing = True
        e.log.clear()
        for _ in range(4):
            hook, receive = finalize(a, e)
            self.assertIsNotNone(hook)
            hook()
            receive()
            graph = o._combine_storage((32,256), "bf16", "cuda", 128)
            self.assertIsNone(graph.last_done)
            self.assertIsNot(graph, eager)
        self.assertFalse(any(row[0] == "query" for row in e.log))
        self.assertNotIn(("wait", "compute", eager_id), e.log)
        self.assertEqual(e.log.count(("combine", "comm")), 4)
        self.assertEqual(len(e.resources), 2)

    def test_tail_peer_still_joins_without_handoff(self):
        a, o, e = setup()
        o._B.ub._CURRENT_CONTEXTS[1] = None
        for run in (prepare, finalize):
            hook, receive = run(a, e)
            self.assertIsNone(hook)
            count = len([v for v in e.log if v[:2] == ("wait", "compute")])
            receive()
            self.assertEqual(len([v for v in e.log if v[:2] == ("wait", "compute")]), count+1)

    def test_lane_storage_and_operation_events_are_distinct(self):
        a, o, e = setup()
        storages = []
        for lane in ((0,0), (1,0), (0,1)):
            e.owner = lane
            hook, receive = finalize(a, e)
            receive()
            storages.append(o._combine_storage((32,256), "bf16", "cuda", 128))
        self.assertEqual(len({id(s) for s in storages}), 3)
        ids = [row[2] for row in e.log if row[0] == "record"]
        self.assertEqual(len(ids), len(set(ids)))

    def test_capture_error_restores_compute_stream(self):
        a, o, e = setup()
        def fail(): raise ValueError("collective failure")
        with self.assertRaisesRegex(ValueError, "collective failure"):
            a.enqueue(fail, ())
        self.assertIs(e.current, e.compute)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(GraphContracts)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    artifact = {"tests_run": result.testsRun, "errors": len(result.errors),
                "failures": len(result.failures), "success": result.wasSuccessful(),
                "gpu_used": False, "qualification": "CPU contracts only"}
    (HERE / "cpu-contract.json").write_text(json.dumps(artifact, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)

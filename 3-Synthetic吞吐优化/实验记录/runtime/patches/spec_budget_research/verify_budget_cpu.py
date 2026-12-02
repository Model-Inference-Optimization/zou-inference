"""CPU-only numerical and live-hook contracts; never imports torch or vLLM."""
from __future__ import annotations
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from budget_policy import (BudgetSettings, ContinuousBudgetPolicy, CostSample,
                           FractionalBudget, OnlineCostModel, Route)
from online_timing import BatchTimingInfo, OnlineTimingRing
from continuous_budget_nightly import (attach_runner, select_native_budget,
                                      verify_sources, EXPECTED_SOURCES)

ROOT = Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm")


def tables():
    draft = np.full(65, 5.0)
    verify = np.array([1.0 if i <= 8 else (3.0 if i <= 12 else 9.0) for i in range(257)])
    return draft, verify


def route_for_tokens(tokens):
    padded = 8 if tokens <= 8 else 12 if tokens <= 12 else 16 if tokens <= 16 else tokens
    return Route("FULL" if padded <= 16 else "NONE", padded, 4)


def manager():
    # Slots deliberately differ from insertion order to check request ownership.
    state = NS(req_id_to_index={"a": 2, "b": 0, "c": 3, "d": 1},
               num_computed_tokens_np=np.full(4, 128000, dtype=np.int32),
               num_computed_prefill_tokens=np.full(4, 124000, dtype=np.int32),
               prefill_len=NS(np=np.full(4, 124000, dtype=np.int32)))
    return NS(req_states=state, num_speculative_steps=3, num_bonus_tokens=1,
              _max_total_logits=256, cost_tables=tables(), _stale_idx=0,
              _stale_confidences=[NS(np=np.full((4, 3), 0.8, dtype=np.float32))],
              _batch_budget=None, get_num_tokens=lambda *_: -1)


def native_method(name):
    source = (ROOT / "v1/worker/gpu/spec_decode/adaptive_verification.py").read_text()
    tree = ast.parse(source)
    cls = next(x for x in tree.body if isinstance(x, ast.ClassDef)
               and x.name == "AdaptiveVerificationManager")
    fn = copy.deepcopy(next(x for x in cls.body if isinstance(x, ast.FunctionDef)
                            and x.name == name))
    fn.decorator_list = []
    namespace = {"np": np, "get_tp_group": lambda: NS(broadcast_object=lambda x, src: x)}
    exec(compile(ast.Module([fn], type_ignores=[]), "native-adaptive-ast", "exec"), namespace)
    return namespace[name]


class PolicyTests(unittest.TestCase):
    def test_fractional_depth_and_capacity_do_not_bank_missing_work(self):
        f = FractionalBudget("2.4")
        self.assertEqual([f.next(1, 3) for _ in range(5)], [2, 2, 3, 2, 3])
        f = FractionalBudget("2.4")
        self.assertEqual(sum(f.next(4, 12) for _ in range(5)), 48)
        f = FractionalBudget("2.4")
        self.assertEqual(f.next(100, 1), 1)
        self.assertEqual(f.next(1, 3), 2)
        self.assertEqual(f.next(0, 0), 0)

    def test_default_matches_real_native_get_num_tokens_before_feedback(self):
        rng = np.random.default_rng(42)
        native = native_method("get_num_tokens")
        for _ in range(60):
            a, b = manager(), manager()
            confidence = rng.uniform(0.1, 0.99, (4, 3)).astype(np.float32)
            a._stale_confidences[0].np[:] = confidence
            b._stale_confidences[0].np[:] = confidence
            caps = rng.integers(0, 4, 4)
            scheduled = {r: int(k + 1) for r, k in zip("abcd", caps)}
            drafts = {r: list(range(int(k))) for r, k in zip("abcd", caps) if k}
            before = copy.deepcopy((scheduled, drafts))
            a_value = native(a, scheduled, drafts)
            policy = ContinuousBudgetPolicy(BudgetSettings(), 3)
            b_value = select_native_budget(b, policy, scheduled, drafts,
                                           lambda *_: route_for_tokens, lambda x: x)
            self.assertEqual(a_value, b_value)
            self.assertEqual(a._batch_budget, b._batch_budget)
            self.assertEqual((scheduled, drafts), before)

    def test_fixed_fractional_target_preserves_compaction_contract(self):
        m = manager()
        policy = ContinuousBudgetPolicy(BudgetSettings(target_depth="2.4"), 3)
        drafts = {r: [9, 10, 11] for r in "abcd"}
        budgets = []
        compact = native_method("compact_batch")
        for _ in range(5):
            total = select_native_budget(m, policy, {r: 4 for r in "abcd"}, drafts,
                                         lambda *_: route_for_tokens, lambda x: x)
            budgets.append(m._batch_budget[2])
            lens, _ = compact(m, np.full(4, 3), np.full(4, 4), np.arange(5) * 4)
            self.assertEqual(int(lens.sum()), total)
        self.assertEqual(sum(budgets), 48)

    def test_zero_budget_mixed_prefill_and_logits_capacity(self):
        m = manager()
        m.req_states.num_computed_prefill_tokens[2] = 123000
        m.req_states.num_computed_tokens_np[2] = 123000
        m._max_total_logits = 4  # All capacity is occupied by native bonus logits.
        policy = ContinuousBudgetPolicy(BudgetSettings(target_depth="2.4"), 3)
        total = select_native_budget(m, policy, {"a": 10, "b": 4, "c": 4, "d": 4},
                                     {r: [1, 2, 3] for r in "bcd"},
                                     lambda *_: route_for_tokens, lambda x: x)
        self.assertEqual(m._batch_budget[2], 0)
        self.assertEqual(total, 13)
        self.assertEqual(m._batch_budget[1]["a"], 10)

    def test_cost_feedback_changes_budget_without_token_or_sampler_changes(self):
        policy = ContinuousBudgetPolicy(BudgetSettings(point_prior=0), 3)
        kwargs = dict(capacities=np.full(4, 3), confidence=np.full((4, 3), 0.85),
                      non_draft_tokens=4, sampling_requests=4, max_budget=12,
                      tables=tables(), route_for_tokens=route_for_tokens,
                      mean_context=128004, mixed_prefill=False)
        initial = policy.select(**kwargs).budget
        # The real graph at 12 rows is much slower in long context than profiling
        # predicted; 8 rows remains inexpensive. The winner must change.
        for _ in range(8):
            for tokens, target in ((8, 1), (12, 25), (16, 60)):
                policy.costs.observe(CostSample(route_for_tokens(tokens), tokens, 4,
                                                128004, False, target, 1, 5), tables())
        after = policy.select(**kwargs).budget
        self.assertNotEqual(initial, after)
        self.assertEqual(after, 4)
        self.assertEqual(policy.costs.observations, 24)

    def test_graph_bucket_costs_are_constant_and_modes_contexts_separate(self):
        costs = OnlineCostModel(BudgetSettings(point_prior=0))
        a = costs.estimate(tables(), route_for_tokens(5), 4, 128004, False)
        b = costs.estimate(tables(), route_for_tokens(8), 4, 128004, False)
        self.assertEqual(a, b)
        costs.observe(CostSample(Route("FULL", 8, 4), 7, 4, 128004, False, 10, 2, 3), tables())
        self.assertNotEqual(costs.estimate(tables(), Route("FULL", 8, 4), 4, 128004, False), a)
        self.assertEqual(costs.estimate(tables(), Route("NONE", 8, 4), 4, 128004, False), a)
        self.assertEqual(costs.estimate(tables(), Route("FULL", 8, 4), 4, 1024, False), a)

    def test_invalid_depth_and_confidences(self):
        with self.assertRaises(ValueError):
            BudgetSettings(target_depth="3.1").validate(3)
        with self.assertRaises(ValueError):
            BudgetSettings(target_depth="2.4", depth_cap="2.3").validate(3)
        p = ContinuousBudgetPolicy(BudgetSettings(), 3)
        with self.assertRaises(ValueError):
            p.select(capacities=np.full(4, 3), confidence=np.full((4, 3), np.nan),
                     non_draft_tokens=4, sampling_requests=4, max_budget=12,
                     tables=tables(), route_for_tokens=route_for_tokens,
                     mean_context=128000, mixed_prefill=False)


class FakeEvent:
    def __init__(self, clock):
        self.clock, self.time, self.ready = clock, None, False
        self.clock.events.append(self)
    def record(self):
        self.time = self.clock.now
        self.ready = False
    def query(self):
        return self.ready
    def elapsed_time(self, other):
        return other.time - self.time
    def synchronize(self):
        raise AssertionError("Online event path must never synchronize")


class Clock:
    def __init__(self):
        self.now = 0.0
        self.events = []
    def event(self):
        return FakeEvent(self)
    def ready(self):
        for e in self.events:
            e.ready = True


class TimingTests(unittest.TestCase):
    def test_pending_events_do_not_block_or_get_reused(self):
        c = Clock()
        ring = OnlineTimingRing(c.event, sample_every=1, capacity=1)
        info = BatchTimingInfo(Route("FULL", 8, 4), 7, 4, 128000, False)
        self.assertTrue(ring.target_start(info))
        c.now = 10; ring.target_end()
        c.now = 13; ring.draft_start()
        c.now = 15; ring.draft_end()
        self.assertEqual(ring.poll(), [])
        self.assertFalse(ring.target_start(info))
        self.assertEqual(len(c.events), 4)
        c.ready()
        sample, = ring.poll()
        self.assertEqual((sample.target_ms, sample.between_ms, sample.draft_ms), (10, 3, 2))
        self.assertTrue(ring.target_start(info))
        self.assertEqual(len(c.events), 4)

    def test_cancelled_partial_sample_is_not_feedback(self):
        c = Clock(); ring = OnlineTimingRing(c.event, sample_every=1, capacity=1)
        info = BatchTimingInfo(Route("FULL", 8, 4), 7, 4, 128000, False)
        ring.target_start(info)
        c.now = 10; ring.target_end(); ring.cancel()
        c.ready()
        self.assertEqual(ring.poll(), [])
        self.assertEqual(ring.summary()["cancelled"], 1)


class NativeCollector:
    def record_batch(self, *args): pass
    def forward_start(self): pass
    def forward_end(self): pass
    def drafter_start(self): pass
    def drafter_end(self): pass
    def collect(self): return "native-profile-context"


class FakeTensor:
    device = NS(type="cpu")
    def __init__(self, value): self.value = np.asarray(value)
    def __getitem__(self, key): return FakeTensor(self.value[key])
    def numpy(self): return self.value


class FakeRunner:
    def __init__(self, clock):
        self.clock = clock
        self.num_speculative_steps = 3
        self.step_timing = NativeCollector()
        self.adaptive_verification = manager()
        self.speculator = NS(propose=self.native_propose)
        self.cudagraph_manager = NS(dispatch=lambda n, t, *args, **kw:
            NS(cg_mode=NS(name=route_for_tokens(t).mode),
               num_tokens=route_for_tokens(t).padded_tokens, num_reqs=4))
    def native_propose(self, *args, **kwargs):
        self.clock.now += 2
        return "native-draft-result"
    def prepare_inputs(self, *args):
        return NS(num_tokens=7, num_reqs=4, num_tokens_after_padding=8,
                  num_reqs_after_padding=4, has_prefill=False,
                  seq_lens_cpu_upper_bound=FakeTensor([128000] * 4))
    def execute_model(self, scheduler_output, **kwargs):
        batch = self.prepare_inputs(scheduler_output, NS(req_ids=list("abcd")),
                                    NS(cg_mode=NS(name="FULL"), num_tokens=8, num_reqs=4), 0)
        self.step_timing.record_batch(batch, True)
        self.step_timing.forward_start()
        self.clock.now += 10
        return "native-target-result"


class HookTests(unittest.TestCase):
    def test_actual_instance_hooks_feed_next_native_manager_decision(self):
        c = Clock(); runner = FakeRunner(c)
        state = attach_runner(runner, BudgetSettings(sample_every=1, target_depth="2.4"),
                              event_factory=c.event, broadcast_budget=lambda x: x,
                              uniform_token_count=lambda *a, **k: None,
                              logger=NS(info=lambda *a: None))
        state.runtime_ready = True  # Simulate successful worker compile/cost-profile completion.
        self.assertEqual(runner.execute_model(None), "native-target-result")
        self.assertIs(state.manager, runner.adaptive_verification)
        c.now += 3
        self.assertEqual(runner.speculator.propose(num_speculative_tokens=3), "native-draft-result")
        c.ready()
        runner.execute_model(None)
        self.assertEqual(state.policy.costs.observations, 1)
        total = runner.adaptive_verification.get_num_tokens(
            {r: 4 for r in "abcd"}, {r: [1, 2, 3] for r in "abcd"})
        self.assertEqual(total, 13)
        self.assertEqual(runner.step_timing.collect(), "native-profile-context")

    def test_dummy_and_skip_drafts_do_not_pollute_live_costs(self):
        c = Clock(); runner = FakeRunner(c)
        state = attach_runner(runner, BudgetSettings(sample_every=1),
                              event_factory=c.event, broadcast_budget=lambda x: x,
                              uniform_token_count=lambda *a, **k: None,
                              logger=NS(info=lambda *a: None))
        state.runtime_ready = True  # Simulate successful worker compile/cost-profile completion.
        runner.execute_model(None, dummy_run=True)
        runner.speculator.propose(dummy_run=True)
        self.assertEqual(state.ring.steps, 0)
        runner.execute_model(None)
        runner.speculator.propose(num_speculative_tokens=0)
        c.ready(); state.harvest()
        self.assertEqual(state.policy.costs.observations, 0)
        self.assertEqual(state.ring.cancelled, 1)

    def test_real_warmup_steps_do_not_attach_before_native_costs(self):
        c = Clock(); runner = FakeRunner(c)
        runner.adaptive_verification.cost_tables = None
        state = attach_runner(runner, BudgetSettings(sample_every=1),
                              event_factory=c.event, broadcast_budget=lambda x: x,
                              uniform_token_count=lambda *a, **k: None,
                              logger=NS(info=lambda *a: None))
        # Sparse MLA startup uses ordinary execute_model, dummy_run=False.
        self.assertEqual(runner.execute_model(None), "native-target-result")
        self.assertIsNone(state.manager)
        self.assertEqual(state.ring.steps, 0)
        runner.adaptive_verification.cost_tables = tables()
        state.runtime_ready = True
        runner.execute_model(None)
        self.assertIs(state.manager, runner.adaptive_verification)

    def test_sources_and_native_admission_rejection_are_not_replaced(self):
        verify_sources(ROOT)
        source = Path(__file__).with_name("continuous_budget_nightly.py").read_text()
        assignments = [ast.unparse(n.targets[0]) for n in ast.walk(ast.parse(source))
                       if isinstance(n, ast.Assign) and n.targets]
        self.assertFalse(any(x.endswith((".compact_batch", ".reallocate_drafts",
                                         ".record_confidences", ".sample", ".sample_tokens"))
                             for x in assignments))
        self.assertNotIn(".synchronize(", Path(__file__).with_name("online_timing.py").read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__)))
    import sys
    report = {"ok": result.wasSuccessful(), "tests": result.testsRun,
              "failures": len(result.failures), "errors": len(result.errors),
              "gpu_used": False, "torch_imported": "torch" in sys.modules,
              "vllm_imported": "vllm" in sys.modules,
              "source_hashes": verify_sources(ROOT),
              "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in Path(__file__).parent.glob("*.py")}}
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()

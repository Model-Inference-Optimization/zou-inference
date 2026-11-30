"""CPU-only boundary checks; vLLM and torch are never imported."""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from tuning_control import ControlError, Settings, parse_settings


class FakeAsyncScheduler:
    def __init__(self):
        self.running = []
        self.waiting = []
        self.kv_holding_waiting = []
        self.async_kv_waiting = []
        self.requests = {}
        self.finished_req_ids = set()
        self.connector = self.ec_connector = None
        self.local_prefill_interval = 1
        self.max_num_scheduled_tokens = 8192
        self.scheduler_config = types.SimpleNamespace(
            long_prefill_token_threshold=0, max_num_batched_tokens=8192
        )
        self.cache_aware_window = 0
        self.cache_config = types.SimpleNamespace(enable_prefix_caching=True)
        self.policy = types.SimpleNamespace(name="FCFS")
        self.current_step = self.num_executed_steps = 0
        self.last_prefill_step = -1
        self.added = []
        self.schedule_calls = []

    def get_request_counts(self):
        return len(self.running), sum(
            map(len, (self.waiting, self.kv_holding_waiting, self.async_kv_waiting))
        )

    def has_finished_requests(self):
        return bool(self.finished_req_ids)

    def add_request(self, request):
        self.added.append(request)
        self.waiting.append(request)
        self.requests[request.request_id] = request

    def schedule(self, throttle_prefills=False):
        self.current_step += 1
        self.schedule_calls.append((list(self.running), throttle_prefills))
        return types.SimpleNamespace(
            budget=self.max_num_scheduled_tokens,
            waiting=list(self.waiting),
            num_scheduled_tokens={item.request_id: 1 for item in self.running},
        )

    def update_from_output(self, scheduler_output, model_runner_output):
        if model_runner_output == "fail":
            raise ValueError("native output failure")
        return "native-result"


def load_scheduler_without_vllm():
    name = "vllm.v1.core.sched.async_scheduler"
    fake_modules = {
        module: types.ModuleType(module)
        for module in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", name)
    }
    fake_modules[name].AsyncScheduler = FakeAsyncScheduler
    spec = importlib.util.spec_from_file_location(
        "prose_tuning_scheduler_test", Path(__file__).with_name("prose_tuning_scheduler.py")
    )
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, fake_modules):
        spec.loader.exec_module(module)
    return module.TunableDecodeFirstScheduler


Tunable = load_scheduler_without_vllm()
DEFAULT = dict(interval=1, token_budget=8192, long_prefill_threshold=0, cache_window=0)


def request(name, prefill=False):
    return types.SimpleNamespace(request_id=name, is_prefill_chunk=prefill)


class TuningTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "epoch.json"

    def write(self, **changes):
        value = {**DEFAULT, **changes}
        self.path.write_text(json.dumps(value))
        return value

    def scheduler(self):
        with patch.dict(os.environ, {"PROSE_SCHED_CONTROL": str(self.path)}):
            return Tunable()

    def drain(self, scheduler):
        scheduler.running.clear()
        scheduler.waiting.clear()
        scheduler.requests.clear()
        scheduler.finished_req_ids.clear()

    def test_default_no_env_preserves_original_fields_and_requests(self):
        with patch.dict(os.environ, {}, clear=True):
            scheduler = Tunable()
        incoming = request("one")
        scheduler.add_request(incoming)
        self.assertEqual(scheduler._prose_control.original, Settings(**DEFAULT))
        self.assertEqual(scheduler.added, [incoming])
        self.assertEqual(scheduler.schedule().budget, 8192)

    def test_first_add_applies_before_waiting_without_idle_schedule(self):
        self.write(interval=4, token_budget=1024, long_prefill_threshold=512, cache_window=8)
        scheduler = self.scheduler()
        incoming = request("first")
        scheduler.add_request(incoming)
        self.assertEqual(scheduler.waiting, [incoming])
        self.assertEqual(scheduler.local_prefill_interval, 4)
        self.assertEqual(scheduler.max_num_scheduled_tokens, 1024)
        self.assertEqual(scheduler.scheduler_config.long_prefill_token_threshold, 512)
        self.assertEqual(scheduler.cache_aware_window, 8)
        self.assertEqual(scheduler.scheduler_config.max_num_batched_tokens, 8192)
        self.assertEqual(scheduler.last_prefill_step, -1)
        applied = json.loads(self.path.with_name("epoch.json.applied.json").read_text())
        self.assertEqual(applied["settings"]["token_budget"], 1024)
        self.assertIn("applied_at", applied)

    def test_active_job_freezes_changes_and_never_loses_requests(self):
        self.write(token_budget=1024)
        scheduler = self.scheduler()
        first, second = request("first"), request("second")
        scheduler.add_request(first)
        self.write(token_budget=4096, interval=8)
        scheduler.add_request(second)
        self.assertEqual(scheduler.schedule().budget, 1024)
        self.assertEqual(scheduler.added, [first, second])
        self.assertEqual(scheduler.waiting, [first, second])
        self.drain(scheduler)
        scheduler.add_request(request("next-job"))
        self.assertEqual(scheduler.max_num_scheduled_tokens, 4096)
        self.assertEqual(scheduler.local_prefill_interval, 8)

    def test_budget_returns_to_original_after_repeated_idle_epochs(self):
        scheduler = self.scheduler()
        for epoch, budget in enumerate((512, 8192, 2048, 8192), 1):
            self.write(token_budget=budget)
            self.assertEqual(scheduler.schedule().budget, budget)
            self.assertEqual(scheduler._prose_control.epoch, epoch)
            self.assertEqual(scheduler.scheduler_config.max_num_batched_tokens, 8192)

    def test_missing_and_malformed_fail_before_first_request(self):
        scheduler = self.scheduler()
        with self.assertRaises(ControlError):
            scheduler.add_request(request("missing"))
        self.assertFalse(scheduler.requests)
        self.path.write_text("{malformed")
        with self.assertRaises(ControlError):
            scheduler.add_request(request("bad"))
        self.assertFalse(scheduler.added)

    def test_pending_malformed_epoch_does_not_interrupt_active_job(self):
        self.write(token_budget=1024)
        scheduler = self.scheduler()
        scheduler.add_request(request("active"))
        self.path.write_text("invalid")
        self.assertEqual(scheduler.schedule().budget, 1024)
        self.drain(scheduler)
        with self.assertRaises(ControlError):
            scheduler.add_request(request("new"))
        self.assertEqual(len(scheduler.added), 1)

    def test_all_waiting_queues_sessions_and_cleanup_block_apply(self):
        for blocker in ("kv_holding_waiting", "async_kv_waiting", "requests"):
            with self.subTest(blocker=blocker):
                scheduler = self.scheduler()
                self.write(token_budget=512)
                container = getattr(scheduler, blocker)
                if isinstance(container, dict):
                    container["streaming"] = request("streaming")
                elif isinstance(container, set):
                    container.add("finished")
                else:
                    container.append(request("waiting"))
                self.assertEqual(scheduler.schedule().budget, 8192)
                self.assertEqual(scheduler._prose_control.epoch, 0)

    def test_completion_notification_alone_does_not_miss_next_epoch(self):
        self.write(token_budget=1024)
        scheduler = self.scheduler()
        scheduler.finished_req_ids.add("old-completed-request")
        scheduler.add_request(request("new-job"))
        self.assertEqual(scheduler.max_num_scheduled_tokens, 1024)

    def test_connector_pending_work_blocks_apply(self):
        scheduler = self.scheduler()
        self.write(token_budget=512)
        scheduler.connector = types.SimpleNamespace(has_pending_push_work=lambda: True)
        self.assertEqual(scheduler.schedule().budget, 8192)

    def test_stable_decode_first_partition_and_super_arguments(self):
        with patch.dict(os.environ, {}, clear=True):
            scheduler = Tunable()
        p1, d1, p2, d2 = request("p1", True), request("d1"), request("p2", True), request("d2")
        scheduler.running[:] = [p1, d1, p2, d2]
        scheduler.schedule(throttle_prefills=True)
        self.assertEqual(scheduler.running, [d1, d2, p1, p2])
        self.assertEqual(scheduler.schedule_calls[-1], ([d1, d2, p1, p2], True))

    def test_strict_keys_types_and_bounds(self):
        invalid = [
            {**DEFAULT, "interval": True}, {**DEFAULT, "token_budget": 512.0},
            {**DEFAULT, "interval": 0}, {**DEFAULT, "interval": 17},
            {**DEFAULT, "token_budget": 511}, {**DEFAULT, "token_budget": 8193},
            {**DEFAULT, "long_prefill_threshold": -1},
            {**DEFAULT, "long_prefill_threshold": 8193},
            {**DEFAULT, "cache_window": 65}, {**DEFAULT, "unknown": 1},
            {key: value for key, value in DEFAULT.items() if key != "interval"}, [],
        ]
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ControlError):
                parse_settings(json.dumps(value).encode())
        with self.assertRaises(ControlError):
            parse_settings(b'{"interval":1,"interval":2,"token_budget":8192,"long_prefill_threshold":0,"cache_window":0}')

    def test_record_failure_keeps_old_settings_and_rejects_request(self):
        self.write(token_budget=512)
        scheduler = self.scheduler()
        with patch.object(scheduler._prose_control, "_record", side_effect=ControlError("disk")):
            with self.assertRaises(ControlError):
                scheduler.add_request(request("unrecorded"))
        self.assertEqual(scheduler.max_num_scheduled_tokens, 8192)
        self.assertFalse(scheduler.requests)

    def test_atomic_record_failure_leaves_prior_authoritative_record(self):
        self.write(token_budget=512)
        scheduler = self.scheduler()
        scheduler.schedule()
        record_path = self.path.with_name("epoch.json.applied.json")
        prior_record = record_path.read_bytes()
        self.write(token_budget=1024)
        with patch("tuning_control.os.replace", side_effect=OSError("disk")):
            with self.assertRaises(ControlError):
                scheduler.add_request(request("uncommitted"))
        self.assertEqual(record_path.read_bytes(), prior_record)
        self.assertEqual(scheduler.max_num_scheduled_tokens, 512)
        self.assertFalse(scheduler.requests)
        self.assertFalse(list(self.path.parent.glob("*.tmp")))
        self.assertEqual(len(list(self.path.parent.glob("*.applied*"))), 1)

    def test_cpu_harness_does_not_import_torch_or_vllm(self):
        self.assertNotIn("torch", sys.modules)
        self.assertNotIn("vllm", sys.modules)

    def test_async_output_blocks_apply_after_abort_until_native_output_processed(self):
        self.write()
        scheduler = self.scheduler()
        scheduler.add_request(request("active"))
        scheduler.running[:] = scheduler.waiting
        scheduler.waiting.clear()
        output = scheduler.schedule()
        self.drain(scheduler)  # Simulate abort before the GPU result arrives.
        self.write(token_budget=512)
        self.assertEqual(scheduler.schedule().budget, 8192)
        with self.assertRaises(ValueError):
            scheduler.update_from_output(output, "fail")
        self.assertEqual(scheduler.schedule().budget, 8192)
        self.assertEqual(scheduler.update_from_output(output, None), "native-result")
        self.assertEqual(scheduler.schedule().budget, 512)


if __name__ == "__main__":
    unittest.main()

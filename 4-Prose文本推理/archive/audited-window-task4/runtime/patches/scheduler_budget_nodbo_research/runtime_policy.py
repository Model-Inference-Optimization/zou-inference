"""Task3-only idle transaction for scheduler budget and native scheduler budget.

No vLLM, CUDA, network, file write or service operation occurs at import.
The existing AsyncLLM collective RPC coordinates explicit EngineCore/Worker
ACKs; no DP collective is introduced into the model execution path.
"""
from __future__ import annotations
import asyncio
from functools import wraps
from hashlib import sha256
import json
import uuid

METHOD = "task3_scheduler_budget_nodbo"
FIELDS = ("max_num_scheduled_tokens",)


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def policy(value):
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError("Only max_num_scheduled_tokens is supported")
    if any(type(value[k]) is not int or value[k] < 1 for k in FIELDS):
        raise ValueError("Policy fields must be positive integers (not bool)")
    return {k: value[k] for k in FIELDS}


def current(config, budget=None):
    scheduler = config.scheduler_config
    return {FIELDS[0]: budget if budget is not None else (
        scheduler.max_num_scheduled_tokens or scheduler.max_num_batched_tokens)}


def layout(config):
    s, p = config.scheduler_config, config.parallel_config
    return {
        "dp": p.data_parallel_size, "tp": p.tensor_parallel_size,
        "pp": p.pipeline_parallel_size, "ep": p.enable_expert_parallel,
        "enable_dbo": p.enable_dbo, "num_ubatches": p.num_ubatches,
        "ubatch_size": p.ubatch_size, "max_num_seqs": s.max_num_seqs,
        "max_num_batched_tokens": s.max_num_batched_tokens,
    }


def validate_target(target, capacity, fixed):
    policy(target)
    if target[FIELDS[0]] > capacity:
        raise ValueError(f"Scheduled budget exceeds startup capacity {capacity}")
    if (fixed["dp"], fixed["tp"], fixed["pp"]) != (4, 1, 1) or not fixed["ep"]:
        raise ValueError("Only baseline EP4/DP4/TP1/PP1 is reviewed")
    if fixed["enable_dbo"] or fixed["num_ubatches"] != 1:
        raise ValueError("This budget-only path requires native noDBO with one allocated ubatch")

def write_config(config, target):
    # No batch-capacity, DBO, graph or KV setting is written.
    config.scheduler_config.max_num_scheduled_tokens = target[FIELDS[0]]


def capture_worker(worker):
    config, runner = worker.vllm_config, worker.model_runner
    if runner.scheduler_config is not config.scheduler_config or runner.parallel_config is not config.parallel_config:
        raise RuntimeError("Runner/config identities differ; no reliable update path")
    worker._task3_nodbo_budget_startup = {
        "capacity": min(runner.max_num_tokens, current(config)[FIELDS[0]]),
        "layout": layout(config), "initial": current(config),
        "runner_max_num_tokens": runner.max_num_tokens,
    }


def worker_control(worker, phase, txid, target):
    try:
        target = policy(target)
        startup = worker._task3_nodbo_budget_startup
        runner, config = worker.model_runner, worker.vllm_config
        if (runner.scheduler_config is not config.scheduler_config
                or runner.parallel_config is not config.parallel_config
                or runner.max_num_tokens != startup["runner_max_num_tokens"]):
            raise RuntimeError("Runner config references or allocated capacity changed")
        fixed = layout(worker.vllm_config)
        if fixed != startup["layout"]:
            raise RuntimeError("Startup layout or buffer capacity changed")
        if getattr(worker.model_runner, "_task3_dynamic_executor", None) is not None:
            raise RuntimeError("Dynamic executor bypasses native scheduler budget; unsupported")
        validate_target(target, startup["capacity"], fixed)
        rank = worker.vllm_config.parallel_config.data_parallel_rank
        state = getattr(worker, "_task3_nodbo_budget_tx", None)
        if phase == "prepare":
            if state is not None and state.get("status") != "released":
                raise RuntimeError("Another worker transaction is unresolved")
            worker._task3_nodbo_budget_tx = state = {
                "id": txid, "target": target, "status": "prepared", "old": current(worker.vllm_config),
                "old_scheduled_config": worker.vllm_config.scheduler_config.max_num_scheduled_tokens,
            }
        elif phase in ("apply", "rollback", "release"):
            if state is None:
                if phase != "rollback":
                    raise RuntimeError("No worker transaction was prepared")
            elif state["id"] != txid or state["target"] != target:
                raise RuntimeError("Worker transaction identity mismatch")
            elif phase == "apply":
                write_config(worker.vllm_config, target)
            elif phase == "rollback":
                write_config(worker.vllm_config, state["old"])
                worker.vllm_config.scheduler_config.max_num_scheduled_tokens = state["old_scheduled_config"]
                state["status"] = "rolled_back"
            elif phase == "release":
                state["status"] = "released"
        elif phase != "inspect":
            raise ValueError("Unknown worker phase")
        manager = getattr(worker.model_runner, "cudagraph_manager", None)
        catalogue = sorted(str(d) for d in getattr(manager, "graphs", {}))
        return {
            "ok": True, "rank": rank, "phase": phase, "txid": txid,
            "target_digest": digest(target), "capacity": startup["capacity"],
            "layout": fixed, "current": current(worker.vllm_config),
            "graph_catalogue_digest": digest(catalogue),
            "capture_graphs_unchanged": True,
        }
    except Exception as exc:
        return {"ok": False, "phase": phase, "txid": txid,
                "error": f"{type(exc).__name__}: {exc}"}


def assert_idle(engine):
    scheduler = engine.scheduler
    if not engine.is_scheduler_paused() or not getattr(engine, "reject_new_requests", False):
        raise RuntimeError("First complete pause_generation(mode='wait', clear_cache=False)")
    if getattr(engine, "pending_pause", False) or getattr(engine, "engines_running", True):
        raise RuntimeError("DP pause consensus has not completed")
    if not getattr(engine, "ignore_start_dp_wave", False):
        raise RuntimeError("DP engines can still be awakened")
    # has_unfinished_requests alone hides queued work while paused.
    if scheduler.requests or scheduler.has_requests() or getattr(engine, "batch_queue", None):
        raise RuntimeError("Requests, connector work or model outputs remain in flight")


def engine_control(engine, phase, txid, target):
    try:
        target = policy(target)
        assert_idle(engine)
        scheduler = engine.scheduler
        fixed = layout(engine.vllm_config)
        if fixed != scheduler._task3_nodbo_budget_layout:
            raise RuntimeError("Engine startup layout changed")
        validate_target(target, scheduler._task3_nodbo_budget_capacity, fixed)
        state = getattr(engine, "_task3_nodbo_budget_tx", None)
        if phase == "prepare":
            if state is not None and state.get("status") != "released":
                raise RuntimeError("Another engine transaction is unresolved")
            engine._task3_nodbo_budget_tx = state = {
                "id": txid, "target": target, "status": "prepared",
                "old": current(engine.vllm_config, scheduler.max_num_scheduled_tokens),
                "old_scheduled_config": engine.vllm_config.scheduler_config.max_num_scheduled_tokens,
            }
        elif phase in ("apply", "rollback", "release"):
            if state is None:
                if phase != "rollback":
                    raise RuntimeError("No engine transaction was prepared")
            elif state["id"] != txid or state["target"] != target:
                raise RuntimeError("Engine transaction identity mismatch")
        elif phase != "inspect":
            raise ValueError("Unknown engine phase")
        rows = engine.model_executor.collective_rpc(
            "_task3_scheduler_budget_nodbo_worker", timeout=30.0,
            args=(phase, txid, target))
        rank = engine.vllm_config.parallel_config.data_parallel_rank
        if (len(rows) != 1 or not rows[0].get("ok") or rows[0]["rank"] != rank
                or rows[0]["phase"] != phase or rows[0]["txid"] != txid
                or rows[0]["target_digest"] != digest(target)):
            raise RuntimeError(f"Exact TP1 worker ACK missing: {rows}")
        if phase == "apply":
            write_config(engine.vllm_config, target)
            scheduler.max_num_scheduled_tokens = target[FIELDS[0]]
        elif phase == "rollback" and state is not None:
            write_config(engine.vllm_config, state["old"])
            engine.vllm_config.scheduler_config.max_num_scheduled_tokens = state["old_scheduled_config"]
            scheduler.max_num_scheduled_tokens = state["old"][FIELDS[0]]
            state["status"] = "rolled_back"
        elif phase == "release":
            state["status"] = "released"
        value = current(engine.vllm_config, scheduler.max_num_scheduled_tokens)
        if phase == "apply" and (value != target or rows[0]["current"] != target):
            raise RuntimeError("Applied EngineCore/Worker readback differs")
        return {"ok": True, "phase": phase, "txid": txid, "rank": rank,
                "target_digest": digest(target), "current": value,
                "capacity": scheduler._task3_nodbo_budget_capacity, "layout": fixed,
                "worker": rows[0]}
    except Exception as exc:
        # Errors are values so the frontend waits for every rank before rollback.
        return {"ok": False, "phase": phase, "txid": txid,
                "error": f"{type(exc).__name__}: {exc}"}


def check_rows(rows, phase, txid, target):
    if len(rows) != 4 or any(not r.get("ok") for r in rows):
        raise RuntimeError(f"Not all four DP engines acknowledged {phase}: {rows}")
    if sorted(r["rank"] for r in rows) != list(range(4)):
        raise RuntimeError("Duplicate or absent DP rank")
    for row in rows:
        if (row["phase"], row["txid"], row["target_digest"]) != (phase, txid, digest(target)):
            raise RuntimeError("Wrong phase/transaction/policy ACK")
        worker = row["worker"]
        if (worker["rank"] != row["rank"] or not worker["ok"]
                or worker["phase"] != phase or worker["txid"] != txid
                or worker["target_digest"] != digest(target)):
            raise RuntimeError("EngineCore/Worker ACK identity mismatch")
        if row["current"] != worker["current"] or row["layout"] != worker["layout"]:
            raise RuntimeError("EngineCore/Worker runtime policy or layout differs")
    if len({digest(r["layout"]) for r in rows}) != 1:
        raise RuntimeError("DP engine layouts differ")
    if len({r["worker"]["graph_catalogue_digest"] for r in rows}) != 1:
        raise RuntimeError("DP graph catalogues differ")
    if phase in ("apply", "release") and any(r["current"] != target for r in rows):
        raise RuntimeError("Incomplete policy application")


async def transact(frontend, target):
    target = policy(target)
    client = frontend.engine_core
    if (sorted(client.engine_ranks_managed) != list(range(4)) or len(client.core_engines) != 4
            or getattr(client, "client_count", None) != 1):
        raise RuntimeError("One internal DPLB frontend managing all four engines is required")
    lock = getattr(frontend, "_task3_nodbo_budget_lock", None)
    if lock is None:
        frontend._task3_nodbo_budget_lock = lock = asyncio.Lock()
    if lock.locked():
        raise RuntimeError("Another policy transaction is in progress")
    async with lock:
        if getattr(frontend, "_task3_nodbo_budget_failed", False):
            raise RuntimeError("Previous transaction has uncertain ACKs; restart before further changes")
        txid = uuid.uuid4().hex
        async def call(phase):
            rows = await client.call_utility_all_async(
                "_task3_scheduler_budget_nodbo_engine", phase, txid, target)
            check_rows(rows, phase, txid, target)
            return rows
        # Read/validate all ranks before staging any state or touching settings.
        before = await call("inspect")
        if len({digest(r["current"]) for r in before}) != 1:
            raise RuntimeError("DP policies already differ; no mutation performed")
        frontend._task3_nodbo_budget_busy = True
        try:
            await call("prepare")
            applied = await call("apply")
            # Every engine AND worker has acknowledged identical values.
            await call("release")
        except BaseException as exc:
            frontend._task3_nodbo_budget_failed = True
            rollback_error = None
            try:
                restored = await call("rollback")
                expected = {row["rank"]: row["current"] for row in before}
                if any(row["current"] != expected[row["rank"]] for row in restored):
                    raise RuntimeError("Rollback did not restore the exact prior policy")
            except BaseException as rollback_exc:
                rollback_error = f"{type(rollback_exc).__name__}: {rollback_exc}"
            raise RuntimeError(
                f"Policy transaction failed; service stays paused and resume is blocked. "
                f"Restart is required. Cause={exc!r}; rollback_error={rollback_error!r}"
            ) from exc
        finally:
            frontend._task3_nodbo_budget_busy = False
        frontend._task3_nodbo_budget_last = {
            "status": "committed_while_paused", "txid": txid, "policy": target,
            "before": before, "all_dp_ack": applied, "cache_cleared": False,
            "note": "Scheduled budget changes admission only; captured graphs and all allocated capacities stay unchanged.",
        }
        return [frontend._task3_nodbo_budget_last]


def patch_scheduler(cls):
    original = cls.__init__
    @wraps(original)
    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        self._task3_nodbo_budget_capacity = min(self.max_num_scheduled_tokens,
                                        self.scheduler_config.max_num_batched_tokens)
        self._task3_nodbo_budget_layout = layout(self.vllm_config)
    cls.__init__ = init


def patch_worker(cls):
    original = cls.initialize_from_config
    @wraps(original)
    def initialize(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        capture_worker(self)
        return result
    cls.initialize_from_config = initialize
    cls._task3_scheduler_budget_nodbo_worker = worker_control


def patch_engine(cls):
    cls._task3_scheduler_budget_nodbo_engine = engine_control
    original = cls.resume_scheduler
    @wraps(original)
    def resume(self):
        state = getattr(self, "_task3_nodbo_budget_tx", None)
        if state is not None and state.get("status") != "released":
            raise RuntimeError("Unresolved policy transaction blocks resume")
        return original(self)
    cls.resume_scheduler = resume


def patch_frontend(cls):
    original_rpc, original_resume = cls.collective_rpc, cls.resume_generation
    @wraps(original_rpc)
    async def rpc(self, method, timeout=None, args=(), kwargs=None):
        if method != METHOD:
            return await original_rpc(self, method, timeout, args, kwargs)
        if len(args) != 1 or kwargs:
            raise ValueError("Pass one JSON policy string in args; no kwargs")
        return await transact(self, args[0])
    @wraps(original_resume)
    async def resume(self):
        if getattr(self, "_task3_nodbo_budget_busy", False) or getattr(self, "_task3_nodbo_budget_failed", False):
            raise RuntimeError("Policy transaction is unresolved; resume blocked")
        return await original_resume(self)
    cls.collective_rpc, cls.resume_generation = rpc, resume

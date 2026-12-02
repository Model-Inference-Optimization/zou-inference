"""CPU-only: four EngineCore/Worker pairs, no torch/vLLM imports or service."""
from __future__ import annotations
import asyncio
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

sys.dont_write_bytecode = True
import runtime_policy as p
import bootstrap

OLD = dict(zip(p.FIELDS, (8192, 512, 32)))
NEW = dict(zip(p.FIELDS, (4096, 256, 64)))


def config(rank):
    return NS(
        scheduler_config=NS(max_num_batched_tokens=8192, max_num_scheduled_tokens=None,
                            max_num_seqs=64),
        parallel_config=NS(data_parallel_size=4, data_parallel_rank=rank,
                           tensor_parallel_size=1, pipeline_parallel_size=1,
                           enable_expert_parallel=True, enable_dbo=False,
                           num_ubatches=1, ubatch_size=1,
                           dbo_prefill_token_threshold=512, dbo_decode_token_threshold=32))


class Scheduler:
    def __init__(self, config):
        self.vllm_config = config
        self.scheduler_config = config.scheduler_config
        self.max_num_scheduled_tokens = 8192
        self.requests = {}
        self.pending_work = False
    def has_requests(self):
        return self.pending_work


class Worker:
    def __init__(self, config):
        self.vllm_config = config
        self.model_runner = NS(scheduler_config=config.scheduler_config,
            parallel_config=config.parallel_config, max_num_tokens=8192,
            cudagraph_manager=NS(graphs={"native32": object(), "dbo32": object()}))
    def initialize_from_config(self, _):
        return "initialized"


class Executor:
    def __init__(self, worker):
        self.worker = worker
        self.fault = None
    def collective_rpc(self, method, timeout, args):
        row = getattr(self.worker, method)(*args)
        if self.fault and args[0] == self.fault:
            row = dict(row, ok=False, error="injected worker ACK failure")
        return [row]


class Engine:
    def __init__(self, rank, shared=False):
        self.vllm_config = config(rank)
        self.scheduler = Scheduler(self.vllm_config)
        worker_config = self.vllm_config if shared else copy.deepcopy(self.vllm_config)
        self.worker = Worker(worker_config)
        self.worker.initialize_from_config(None)
        self.model_executor = Executor(self.worker)
        self.reject_new_requests = True
        self.pending_pause = False
        self.engines_running = False
        self.ignore_start_dp_wave = True
        self.batch_queue = []
        self.paused = True
    def is_scheduler_paused(self):
        return self.paused
    def resume_scheduler(self):
        self.paused = False


class Client:
    def __init__(self, shared=False):
        self.engine_ranks_managed = [0, 1, 2, 3]
        self.client_count = 1
        self.core_engines = [Engine(i, shared) for i in range(4)]
        self.fault = None
        self.calls = []
    async def call_utility_all_async(self, method, phase, txid, target):
        self.calls.append(phase)
        rows = [getattr(e, method)(phase, txid, target) for e in self.core_engines]
        if self.fault and self.fault[0] == phase:
            fault = self.fault[1]
            if fault == "missing":
                return rows[:-1]
            if fault == "duplicate":
                rows[-1] = rows[0]
            if fault == "digest":
                rows[-1] = dict(rows[-1], target_digest="wrong")
            if fault == "raise":
                raise RuntimeError("injected lost response after execution")
            if fault == "worker":
                rows[-1]["worker"] = dict(rows[-1]["worker"], rank=99)
        return rows


class Frontend:
    def __init__(self, shared=False):
        self.engine_core = Client(shared)
    async def collective_rpc(self, method, timeout=None, args=(), kwargs=None):
        return ("native", method, args)
    async def resume_generation(self):
        for engine in self.engine_core.core_engines:
            engine.resume_scheduler()


p.patch_scheduler(Scheduler)
p.patch_worker(Worker)
p.patch_engine(Engine)
p.patch_frontend(Frontend)


class Contract(unittest.IsolatedAsyncioTestCase):
    async def apply(self, f, target=NEW):
        return await f.collective_rpc(p.METHOD,args=(json.dumps(target),))
    def check(self,f,target):
        for e in f.engine_core.core_engines:
            self.assertEqual(p.current(e.vllm_config,e.scheduler.max_num_scheduled_tokens),target)
            self.assertEqual(p.current(e.worker.vllm_config),target)
            self.assertEqual(e.worker.model_runner.max_num_tokens,8192)
            self.assertEqual(e.vllm_config.scheduler_config.max_num_batched_tokens,8192)
            self.assertFalse(e.vllm_config.parallel_config.enable_dbo)
            self.assertEqual(e.vllm_config.parallel_config.num_ubatches,1)
            self.assertEqual(e.vllm_config.parallel_config.dbo_decode_token_threshold,32)
            self.assertEqual(e.vllm_config.parallel_config.dbo_prefill_token_threshold,512)
    async def test_repeat_without_changing_capacity_or_dbo(self):
        for shared in (True,False):
            f=Frontend(shared)
            for value in (4096,2048,6144,8192):
                target={"max_num_scheduled_tokens":value}
                result=await self.apply(f,target);self.check(f,target)
                self.assertEqual(len(result[0]["all_dp_ack"]),4)
    async def test_invalid_fields_and_capacity(self):
        for target in ({},{"max_num_scheduled_tokens":True},{"max_num_scheduled_tokens":0},
                       {"max_num_scheduled_tokens":8193},dict(NEW,dbo_decode_token_threshold=128)):
            f=Frontend()
            with self.assertRaises((ValueError,RuntimeError)):await self.apply(f,target)
            self.check(f,OLD)
    async def test_idle_all_ranks(self):
        for change in (lambda e:setattr(e,"paused",False),lambda e:e.scheduler.requests.update({"x":1}),
                       lambda e:e.batch_queue.append(1),lambda e:setattr(e,"pending_pause",True)):
            f=Frontend();change(f.engine_core.core_engines[2])
            with self.assertRaises(RuntimeError):await self.apply(f)
            self.check(f,OLD)
    async def test_layout_dbo_and_dynamic_executor_refused(self):
        for change in (lambda e:setattr(e.vllm_config.parallel_config,"enable_dbo",True),
                       lambda e:setattr(e.worker.model_runner,"_task3_dynamic_executor",object()),
                       lambda e:setattr(e.worker.model_runner,"max_num_tokens",1024)):
            f=Frontend();change(f.engine_core.core_engines[1])
            with self.assertRaises(RuntimeError):await self.apply(f)
            self.assertNotIn("apply",f.engine_core.calls)
    async def test_missing_and_forged_ack_roll_back(self):
        for phase in ("prepare","apply","release"):
            for fault in ("missing","duplicate","digest","worker","raise"):
                f=Frontend();f.engine_core.fault=(phase,fault)
                with self.assertRaises(RuntimeError):await self.apply(f)
                self.check(f,OLD)
                with self.assertRaises(RuntimeError):await f.resume_generation()
    async def test_none_config_exact_rollback(self):
        f=Frontend(True);f.engine_core.fault=("release","raise")
        with self.assertRaises(RuntimeError):await self.apply(f)
        for e in f.engine_core.core_engines:self.assertIsNone(e.vllm_config.scheduler_config.max_num_scheduled_tokens)
        self.check(f,OLD)
    async def test_graph_catalogue_and_other_rpc(self):
        f=Frontend();f.engine_core.core_engines[3].worker.model_runner.cudagraph_manager.graphs["extra"]=object()
        with self.assertRaises(RuntimeError):await self.apply(f)
        f=Frontend()
        self.assertEqual(await f.collective_rpc("state",args=()),("native","state",()))
    async def test_pins_and_no_gpu_imports(self):
        self.assertEqual(len(bootstrap.verify_sources()),5)
        self.assertNotIn("torch",sys.modules);self.assertNotIn("vllm",sys.modules)
if __name__=="__main__":unittest.main(verbosity=2)

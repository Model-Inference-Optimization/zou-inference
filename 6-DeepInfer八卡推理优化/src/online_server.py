"""Minimal OpenAI streaming gateway for DeepInfer's synchronous DP engine.

Only the chat completion subset needed by synthetic-v1 is implemented.
Bind to loopback and publish through a controlled tunnel.
"""
from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import queue
import secrets
import sys
import threading
import time
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get('DEEPINFER_HF_MODEL_DIR', str(ROOT.parent / 'models/DeepSeek-V4.1-Flash-1017'))
MODEL_ID = os.getenv('MODEL_ID', 'deepseek-v4-flash')
sys.path.insert(0, str(Path(os.environ.get('DEEPINFER_SOURCE', ROOT / 'src/DeepInfer')) / 'examples'))
from _config import create_llm, setup_common_env


class Message(BaseModel):
    role: str
    content: str | list


class StreamOptions(BaseModel):
    include_usage: bool = False


class ChatRequest(BaseModel):
    model: str
    messages: list[Message]
    stream: bool = True
    stream_options: StreamOptions | None = None
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    temperature: float = Field(default=0, ge=0)
    top_p: float = Field(default=1, gt=0, le=1)
    seed: int | None = None
    stop: str | list[str] | None = None


def rank_main(rank: int, commands: mp.Queue, events: mp.Queue, ready: mp.Queue) -> None:
    setup_common_env(model_name=MODEL, sampler_force_topk=1024,
                     set_override_experts=True, enable_eplb=True)
    os.environ['DEEPINFER_EXPERT_REARRANGEMENT_STEP_INTERVAL'] = '1000'
    llm = create_llm(MODEL, rank, ep_size=8, cp_size=1, data_parallel_size=8,
                     max_num_batched_tokens=int(os.getenv("TASK8_MAX_BATCH_TOKENS", "8192")), max_model_len=32768,
                     max_num_seqs=64, gpu_memory_utilization=0.85,
                     lookahead_tokens=min(1, int(os.getenv('DEEPINFER_USE_NEXTN_DECODE', '5'))))
    from deepinfer.sampling_params import SamplingParams
    from deepinfer._C.engine import RequestOutput
    import numpy as np
    tokenizer = llm.get_tokenizer()
    engine = llm.llm_engine
    active: dict[str, dict] = {}
    ready.put((rank, 'ready', None))
    was_active = False
    import faulthandler, signal
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    print(f'rank {rank} entering loop', flush=True)
    try:
        while True:
            received = False
            for _ in range(128):
                try:
                    command = commands.get_nowait()
                except queue.Empty:
                    break
                received = True
                if command['type'] == 'stop':
                    return
                if command['type'] == 'abort':
                    engine.abort_request(command['id'])
                    active.pop(command['id'], None)
                    continue
                request_id = command['id']
                print(f'rank {rank} got request {request_id}', flush=True)
                try:
                    messages = command['messages']
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                                           add_generation_prompt=True)
                    ids = np.asarray(tokenizer.encode(prompt), dtype=np.int32)
                    params = SamplingParams(temperature=command['temperature'],
                                            top_p=command['top_p'],
                                            max_tokens=command['max_tokens'],
                                            ignore_eos=True,
                                            seq_seed=command['seed'])
                    print(f'rank {rank} adding request {request_id}, tokens={len(ids)}', flush=True)
                    engine.add_request(user_id='bench', request_id=request_id,
                                       sampling_params=params, prompt_token_ids=ids)
                    print(f'rank {rank} added request {request_id}', flush=True)
                    active[request_id] = {'prompt_tokens': len(ids), 'completion_tokens': 0}
                    events.put({'id': request_id, 'type': 'start', 'prompt_tokens': len(ids)})
                except Exception as exc:
                    events.put({'id': request_id, 'type': 'error', 'message': repr(exc)})
            unfinished = engine.has_unfinished_requests()
            if unfinished:
                if not was_active: print(f'rank {rank} starting steps', flush=True)
                outputs = engine.step()
                was_active = True
            elif was_active:
                outputs = engine.flush_inflight_reqs()
                was_active = False
            else:
                outputs = ()
                if not received:
                    time.sleep(0.002)
            for raw_output in outputs:
                output = RequestOutput.clone(raw_output)
                request_id = output.request_id
                if request_id not in active:
                    continue
                state = active[request_id]
                token = tokenizer.decode([output.token_id], skip_special_tokens=True)
                state['completion_tokens'] += 1
                events.put({'id': request_id, 'type': 'token', 'text': token})
                if output.finished:
                    events.put({'id': request_id, 'type': 'finish',
                                'reason': output.finish_reason or 'length',
                                'prompt_tokens': state['prompt_tokens'],
                                'completion_tokens': state['completion_tokens']})
                    del active[request_id]
    finally:
        llm.close()


class Controller:
    def __init__(self) -> None:
        self.ctx = mp.get_context('spawn')
        self.commands = [self.ctx.Queue() for _ in range(8)]
        self.events = [self.ctx.Queue() for _ in range(8)]
        self.ready = self.ctx.Queue()
        self.procs = [self.ctx.Process(target=rank_main,
                                      args=(r, self.commands[r], self.events[r], self.ready))
                      for r in range(8)]
        self.pending: dict[str, queue.Queue] = {}
        self.request_ranks: dict[str, int] = {}
        self.lock = threading.Lock()
        self.counter = 0
        self.alive = False

    def start(self) -> None:
        for proc in self.procs:
            proc.start()
        for rank in range(8):
            threading.Thread(target=self.route, args=(rank,), daemon=True).start()
        seen = set()
        deadline = time.monotonic() + 3600
        while len(seen) < 8:
            if time.monotonic() > deadline:
                raise RuntimeError('DeepInfer rank initialization timed out')
            try:
                rank, state, detail = self.ready.get(timeout=5)
            except queue.Empty:
                if any(p.exitcode is not None for p in self.procs):
                    raise RuntimeError('DeepInfer rank exited during initialization')
                continue
            if state != 'ready':
                raise RuntimeError(f'rank {rank}: {detail}')
            seen.add(rank)
            print(f'rank {rank} ready ({len(seen)}/8)', flush=True)
        self.alive = True

    def route(self, rank: int) -> None:
        while True:
            event = self.events[rank].get()
            with self.lock:
                target = self.pending.get(event['id'])
            if target is not None:
                target.put(event)

    def submit(self, request: ChatRequest) -> tuple[str, queue.Queue]:
        with self.lock:
            self.counter += 1
            request_id = str(self.counter)
            q: queue.Queue = queue.Queue()
            self.pending[request_id] = q
            rank = (self.counter - 1) % 8
            self.request_ranks[request_id] = rank
        self.commands[rank].put(dict(type='generate', id=request_id,
                                     messages=[m.model_dump() for m in request.messages],
                                     temperature=request.temperature, top_p=request.top_p,
                                     max_tokens=request.max_completion_tokens or request.max_tokens or 1024,
                                     seed=request.seed if request.seed is not None else secrets.randbits(64)))
        return request_id, q

    def forget(self, request_id: str, abort: bool = False) -> None:
        with self.lock:
            self.pending.pop(request_id, None)
            rank = self.request_ranks.pop(request_id, None)
        if abort and rank is not None:
            self.commands[rank].put({"type": "abort", "id": request_id})


controller: Controller | None = None
app = FastAPI(docs_url=None, redoc_url=None)


@app.on_event('startup')
def startup() -> None:
    global controller
    controller = Controller()
    controller.start()


@app.get('/health')
def health() -> dict:
    return {'ready': controller is not None and controller.alive}


@app.get('/v1/models')
def models() -> dict:
    if controller is None or not controller.alive:
        raise HTTPException(503, 'model initializing')
    return {'object': 'list', 'data': [{'id': MODEL_ID, 'object': 'model', 'owned_by': 'task8'}]}


@app.post('/v1/chat/completions')
async def chat(request: ChatRequest, authorization: str | None = Header(default=None)):
    expected = os.environ.get('TASK8_API_KEY')
    if expected and authorization != f'Bearer {expected}':
        raise HTTPException(401, 'unauthorized')
    if request.model != MODEL_ID:
        raise HTTPException(404, 'model not found')
    if not request.stream:
        raise HTTPException(400, 'stream=true required')
    if controller is None or not controller.alive:
        raise HTTPException(503, 'model initializing')
    if request.stop:
        raise HTTPException(400, 'stop sequences unsupported')
    request_id, events = controller.submit(request)
    created = int(time.time())

    def chunk(delta: dict, finish_reason=None, usage=None) -> str:
        value = {'id': f'chatcmpl-{request_id}', 'object': 'chat.completion.chunk',
                 'created': created, 'model': MODEL_ID,
                 'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish_reason}]}
        if usage is not None:
            value['usage'] = usage
        return 'data: ' + json.dumps(value, ensure_ascii=False) + '\n\n'

    async def stream():
        started = False
        finished = False
        try:
            yield ": connected\n\n"
            while True:
                try:
                    event = await asyncio.to_thread(events.get, True, 5)
                except queue.Empty:
                    yield ": waiting\n\n"
                    continue
                if event['type'] == 'error':
                    raise RuntimeError(event['message'])
                if event['type'] == 'start':
                    yield chunk({'role': 'assistant', 'content': ''})
                    started = True
                elif event['type'] == 'token':
                    if not started:
                        yield chunk({'role': 'assistant', 'content': ''})
                        started = True
                    if event['text']:
                        yield chunk({'content': event['text']})
                elif event['type'] == 'finish':
                    yield chunk({}, event['reason'])
                    if request.stream_options and request.stream_options.include_usage:
                        prompt = event['prompt_tokens']
                        completion = event['completion_tokens']
                        yield chunk({}, usage={'prompt_tokens': prompt,
                                               'completion_tokens': completion,
                                               'total_tokens': prompt + completion})
                    yield 'data: [DONE]\n\n'
                    finished = True
                    return
        finally:
            controller.forget(request_id, abort=not finished)

    return StreamingResponse(stream(), media_type='text/event-stream')

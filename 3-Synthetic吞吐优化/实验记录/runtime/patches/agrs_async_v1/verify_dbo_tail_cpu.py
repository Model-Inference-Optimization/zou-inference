"""CPU-only regressions using actual task3 callbacks and vLLM context source.

No torch/vLLM import, CUDA initialization, network, or service mutation occurs.
Use --snapshot for a JSON source snapshot, or --project-root on the server.
"""
from __future__ import annotations

import argparse
import ast
import contextlib
from hashlib import sha256
import json
from pathlib import Path
import sys
import textwrap
import threading
from types import SimpleNamespace

from dbo_error_details import EXPECTED_SOURCE_SHA256, rewrite_runner


def sources(args):
    if args.snapshot:
        return json.loads(args.snapshot.read_text())
    base = args.project_root
    vllm = base / ".venv/lib/python3.12/site-packages/vllm"
    return {
        "ubatching": (vllm / "v1/worker/ubatching.py").read_text(),
        "ubatch_utils": (vllm / "v1/worker/gpu/ubatch_utils.py").read_text(),
        "agrs": (base / "task3/runtime/patches/agrs_async_v1/agrs_async_v1.py").read_text(),
    }


class FakeStream:
    def __init__(self, name):
        self.name = name
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)


class FakeEvent:
    def record(self, stream):
        self.stream = stream


def make_runtime(ubatching_source):
    compute, comm = FakeStream("compute"), FakeStream("comm")
    stream_tls = threading.local()
    current_stream = lambda: getattr(stream_tls, "stream", compute)
    fake_torch = SimpleNamespace(
        Tensor=type("UnusedTensor", (), {}),
        Event=FakeEvent,
        cuda=SimpleNamespace(set_stream=lambda stream: setattr(stream_tls, "stream", stream)),
        accelerator=SimpleNamespace(set_device_index=lambda device: None),
        inference_mode=lambda: lambda fn: fn,
    )
    ns = {
        "__name__": "task3_cpu_ubatching",
        "threading": threading,
        "torch": fake_torch,
        "forward_context": SimpleNamespace(_forward_context=None),
        "current_stream": current_stream,
    }
    tree = ast.parse(ubatching_source)
    # Keep actual classes, functions, and state/wrapper assignments; remove imports.
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AnnAssign)):
            keep.append(node)
        elif isinstance(node, ast.Assign) and not any(
            isinstance(t, ast.Name) and t.id == "logger" for t in node.targets
        ):
            keep.append(node)
    module = ast.Module(
        body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *keep],
        type_ignores=[],
    )
    ast.fix_missing_locations(module)
    exec(compile(module, "<actual-ubatching-cpu>", "exec"), ns)
    return SimpleNamespace(**ns), ns, fake_torch, compute, comm, current_stream


def load_agrs(source, runtime, fake_torch):
    module = type(sys)("task3_cpu_agrs")
    sys.modules[module.__name__] = module
    exec(compile(source, "<actual-agrs-cpu>", "exec"), module.__dict__)
    # Actual module functions need live lists/maps as the contexts change them.
    module._BINDINGS = SimpleNamespace(ubatching=runtime, torch=fake_torch)
    return module


def tail_case(source, lengths, patched):
    runtime, ns, fake_torch, compute, comm, _ = make_runtime(source["ubatching"])
    barrier = threading.Barrier(3)
    contexts = runtime.make_ubatch_contexts(2, compute, comm, [object(), object()], barrier)
    runtime._NUM_UBATCHES = ns["_NUM_UBATCHES"]
    runtime._CURRENT_CONTEXTS = ns["_CURRENT_CONTEXTS"]
    agrs = load_agrs(source["agrs"], runtime, fake_torch)
    completed, errors, receipts = [], [], []

    def worker(ctx, count):
        try:
            with ctx:
                for step in range(count):
                    runtime.dbo_maybe_run_recv_hook()
                    receipt = agrs._Receipt((ctx.id, step), compute, FakeEvent(), FakeEvent(), ())
                    receipts.append(receipt)
                    hook, receiver = (
                        agrs._completion_callbacks(receipt) if patched
                        else (receipt.hook, receipt.receive)
                    )
                    if hook is not None:
                        runtime.dbo_register_recv_hook(hook)
                        runtime.dbo_yield()
                    completed.append(receiver())
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(ctx, lengths[ctx.id]), daemon=True) for ctx in contexts]
    for thread in threads:
        thread.start()
    barrier.wait(timeout=2)
    contexts[0].cpu_wait_event.set()
    for thread in threads:
        thread.join(timeout=2)
    assert not any(thread.is_alive() for thread in threads), "CPU cooperative protocol deadlocked"
    if patched:
        assert not errors, errors
        assert len(completed) == sum(lengths)
        assert all(receipt.joined for receipt in receipts)
        assert len(compute.waits) == len(receipts), "communication join was lost or duplicated"
    else:
        assert any(isinstance(exc, AttributeError) and "recv_hook" in str(exc) for exc in errors)
    return {"lengths": lengths, "patched": patched, "completed": len(completed),
            "errors": [f"{type(exc).__name__}: {exc}" for exc in errors]}


def actual_runner_case(source, *, transformed, fail):
    runtime, ns, fake_torch, compute, comm, current_stream = make_runtime(source["ubatching"])
    tree = ast.parse(source["ubatch_utils"])
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "UBatchRunner")
    node = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "begin_capturable_run")
    body = textwrap.dedent("\n".join(source["ubatch_utils"].splitlines()[node.lineno - 1:node.end_lineno]))
    if transformed:
        body = rewrite_runner(body)
    logged = []
    scope = {
        "torch": fake_torch, "threading": threading, "current_stream": current_stream,
        "make_ubatch_contexts": runtime.make_ubatch_contexts,
        "ExitStack": contextlib.ExitStack,
        "override_forward_context": lambda value: contextlib.nullcontext(),
        "slice_model_inputs": lambda inputs, token_slice: {"index": token_slice.start},
        "merge_ubatch_outputs": lambda outputs: outputs,
        "logger": SimpleNamespace(exception=lambda *args: logged.append(args)),
    }
    exec("from __future__ import annotations\n" + body, scope)
    runner = SimpleNamespace(
        num_ubatches=2, capture_stream=compute, comm_stream=comm,
        ready_barrier=threading.Barrier(3), device=SimpleNamespace(index=0),
        sm_control=contextlib.nullcontext(), _pending_finish=None,
    )
    state = SimpleNamespace(
        slices=[SimpleNamespace(token_slice=slice(i, i + 1)) for i in range(2)],
        forward_contexts=[object(), object()],
    )

    def model(index):
        if fail:
            raise ValueError(f"original microbatch {index} failure")
        return {"index": index}

    finish = scope["begin_capturable_run"](runner, model, {}, state)
    if not fail:
        result = finish()
        assert result == [{"index": 0}, {"index": 1}]
        assert not logged
        return {"transformed": transformed, "success_output_unchanged": True}
    try:
        finish()
    except BaseExceptionGroup as group:
        assert transformed
        assert len(group.exceptions) == 2
        assert {str(e) for e in group.exceptions} == {
            "original microbatch 0 failure", "original microbatch 1 failure"
        }
        assert all(getattr(e, "__notes__", []) for e in group.exceptions)
        assert len(logged) == 2
        return {"transformed": True, "reported_original_failures": 2, "immediate_failure_logs": 2}
    except RuntimeError as exc:
        assert not transformed
        assert str(exc.__cause__) == "original microbatch 0 failure"
        return {"transformed": False, "reported_original_failures": 1}
    raise AssertionError("expected original exceptions were lost")


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--snapshot", type=Path)
    group.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    source = sources(args)
    actual = sha256(source["ubatch_utils"].encode()).hexdigest()
    assert actual == EXPECTED_SOURCE_SHA256, actual
    before = set(sys.modules)
    tail = [tail_case(source, (4, 2), patched=False)]
    tail += [tail_case(source, lengths, patched=True) for lengths in [(4, 2), (2, 4), (4, 4), (0, 4), (4, 0)]]
    runner = [actual_runner_case(source, transformed=patched, fail=fail)
              for patched in [False, True] for fail in [False, True]]
    assert not any(name == "torch" or name.startswith("torch.") or name == "vllm" or name.startswith("vllm.")
                   for name in set(sys.modules) - before)
    print(json.dumps({"status": "PASS", "ubatch_utils_sha256": actual,
                      "tail_contracts": tail, "runner_contracts": runner,
                      "torch_or_vllm_imported": False, "gpu_used": False}, indent=2))


if __name__ == "__main__":
    main()

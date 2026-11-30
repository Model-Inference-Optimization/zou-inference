# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Explicit isolated GPU canary, adapted from upstream test_mhc_fused_post_pre.

Default invocation does not import torch/vLLM or initialize CUDA. --execute
requires one idle GPU among physical 4-7. Never starts or stops a model service.
This tests numerical parity and graphs, not serving throughput or C128 gain.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def idle_gpu_uuid(index):
    def query(fields, category):
        command = ["nvidia-smi", "-i", str(index), f"--query-{category}={fields}", "--format=csv,noheader,nounits"]
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
    processes = query("pid,used_memory", "compute-apps")
    if processes:
        raise RuntimeError(f"GPU {index} has compute processes; canary did not initialize CUDA")
    row = next(csv.reader([query("uuid,utilization.gpu,memory.used", "gpu")]))
    uuid, utilization, memory_mb = [item.strip() for item in row]
    if int(utilization) != 0 or int(memory_mb) > 512:
        raise RuntimeError(f"GPU {index} is not idle: utilization={utilization}%, memory={memory_mb} MiB")
    return uuid


@contextmanager
def configuration(module, baseline):
    # An isolated test process can compare both selectors; no live service is
    # patched in place. Captured graphs retain their own already-selected ops.
    candidate = module.mhc_fused_post_pre_split_config
    if baseline:
        module.mhc_fused_post_pre_split_config = module._task3_mhc_original_config
    try:
        yield
    finally:
        module.mhc_fused_post_pre_split_config = candidate


def execute(args):
    uuid = idle_gpu_uuid(args.gpu)
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import mhc_single_pass as overlay
    overlay.install(enabled=True)
    import torch
    from vllm.model_executor.kernels.mhc import tilelang_kernels as kernels
    from vllm.model_executor.kernels.mhc.tilelang import mhc_fused_post_pre_tilelang
    torch.cuda.set_device(0)
    capability = torch.cuda.get_device_capability(0)
    if capability != (12, 0):
        raise RuntimeError(f"this task3 canary is for SM120; selected {capability}")
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    kernel = kernels._MHC_FUSED_TILELANG_KERNEL
    cfg = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_batched_tokens=32))
    warmup = kernel.get_warmup_keys(cfg, hidden_size=4096, hc_mult=4)
    for key in warmup:
        inputs = kernel.warmup_inputs(key)
        assert kernel.dispatch(num_tokens=inputs["residual_in"].shape[0], hidden_size=4096, hc_mult=4) == key
        kernel.compile(key)

    rows = []
    cases = [(n, 4096) for n in [1, 2, 3, 4, 5, 16, 32]] + [(1, 5120)]
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        for tokens, hidden in cases:
            hc, mix = 4, 24
            x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device=device)
            residual = torch.randn((tokens, hc, hidden), dtype=torch.bfloat16, device=device)
            post = torch.randn((tokens, hc, 1), dtype=torch.float32, device=device)
            comb = torch.randn((tokens, hc, hc), dtype=torch.float32, device=device)
            weight = torch.randn((mix, hc * hidden), dtype=torch.float32, device=device) * 1e-4
            scale = torch.randn((3,), dtype=torch.float32, device=device) * .1
            base = torch.randn((mix,), dtype=torch.float32, device=device) * .1
            norm = torch.randn(hidden, dtype=torch.bfloat16, device=device)

            def run():
                return mhc_fused_post_pre_tilelang(
                    x, residual, post, comb, weight, scale, base,
                    1e-6, 1e-6, 1e-6, 1.0, 20, norm_weight=norm, norm_eps=1e-6,
                )

            with configuration(kernels, baseline=True):
                expected = tuple(t.clone() for t in run())
            actual = run()
            errors = []
            for got, want in zip(actual, expected, strict=True):
                # Upstream fused post/pre uses atol=rtol=1e-2.
                torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)
                errors.append(float((got.float() - want.float()).abs().max().item()))

            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(3):
                    run()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                captured = run()
            graph.replay()
            torch.cuda.synchronize()
            for got, want in zip(captured, actual, strict=True):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
            x.mul_(.5)
            residual.add_(.125)
            changed_expected = tuple(t.clone() for t in run())
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            for got, want in zip(captured, changed_expected, strict=True):
                torch.testing.assert_close(got, want, atol=0, rtol=0)
            rows.append({"seed": seed, "tokens": tokens, "hidden_size": hidden,
                         "config": kernels.mhc_fused_post_pre_split_config(tokens, hidden, hc),
                         "max_abs_errors_vs_baseline": errors, "graph_replay": "PASS",
                         "graph_updated_inputs": "PASS"})
    return {"status": "PASS", "gpu_validation": "PASSED", "physical_gpu": args.gpu,
            "gpu_uuid": uuid, "gpu_name": torch.cuda.get_device_name(0),
            "torch_version": torch.__version__, "cuda_version": torch.version.cuda,
            "provenance": kernels._task3_mhc_single_pass, "cases": rows,
            "serving_throughput_measured": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--gpu", type=int, choices=[4, 5, 6, 7], default=4)
    parser.add_argument("--seeds", type=int, choices=range(1, 6), default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("output already exists; raw evidence will not be overwritten")
    if not args.execute:
        result = {"status": "NOT_RUN", "gpu_validation": "NOT_RUN",
                  "reason": "explicit --execute on an idle GPU 4-7 is required"}
    else:
        result = execute(args)
    content = json.dumps(result, indent=2)
    if args.output:
        with args.output.open("x") as handle:
            handle.write(content + "\n")
    print(content)


if __name__ == "__main__":
    main()

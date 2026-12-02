"""Parent-invoked standalone instruction/oracle gate. Does not launch on import."""
from pathlib import Path
import argparse, os, json, hashlib, datetime, traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", type=int, default=0, choices=range(4))
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    out = Path(args.output_dir).resolve()
    if not out.is_relative_to(root / "results"):
        raise RuntimeError("output must remain inside isolated results")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise RuntimeError("requires explicit physical GPU 0,1,2,3 visibility")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("one-process gate; no distributed runtime")
    out.mkdir(parents=True, exist_ok=False)
    (out / "started.json").write_text(json.dumps({"pid": os.getpid(), "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "physical_gpu": args.device}))
    cache = out / "cache"
    os.environ.update(B12X_COMPILE_CACHE_DIR=str(cache / "b12x"), CUTE_DSL_CACHE_DIR=str(cache / "cute"),
                      CUDA_CACHE_PATH=str(cache / "cuda"), XDG_CACHE_HOME=str(cache / "xdg"),
                      PYTHONDONTWRITEBYTECODE="1")
    from .cpu_check import main as cpu_check
    cpu_check()
    from .oracle import data
    import torch
    import cutlass
    from cutlass.cute.runtime import from_dlpack
    from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
    from b12x._lib.utils import current_cuda_stream
    from .kernel import TransposeProbe, NativeOrientationProbe
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    if torch.cuda.get_device_capability(device) != (12, 0):
        raise RuntimeError("this probe requires SM120")
    manifest = json.loads((here / "manifest.json").read_text())
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    records = []
    sentinel = -98765.0

    def tensors(k):
        return (torch.empty((16, k // 8), dtype=torch.int32, device=device),
                torch.empty((8, k), dtype=torch.uint8, device=device),
                torch.empty((16, k // 32), dtype=torch.uint8, device=device),
                torch.empty((8, k // 32), dtype=torch.uint8, device=device))

    def metric(output, ref, valid):
        actual = output[:, :valid].cpu().double()
        expected = torch.tensor(ref, dtype=torch.float64).reshape(16, valid)
        err = (actual - expected).abs()
        maximum = float(err.max()) if valid else 0.0
        rel = float(torch.linalg.vector_norm(actual - expected) / torch.linalg.vector_norm(expected).clamp_min(1e-30)) if valid else 0.0
        # Exact codebook/dyadic tests should be close to correctly accumulated FP32.
        ok = bool(torch.isfinite(actual).all()) and bool(torch.all(err <= 1e-4 + expected.abs() * 1e-5))
        return {"passed": ok, "max_abs": maximum, "relative_l2": rel}

    for k in (32, 64, 128):
        inputs = tensors(k)
        raw = [torch.full((16 * 8 + 32,), sentinel, dtype=torch.float32, device=device) for _ in range(2)]
        outputs = [x[16:-16].view(16, 8) for x in raw]
        views = [from_dlpack(x, assumed_align=4) for x in inputs]
        ov = [from_dlpack(x, assumed_align=4) for x in outputs]
        compiled = []
        for name, cls, output_view in zip(("transpose", "native"), (TransposeProbe, NativeOrientationProbe), ov):
            spec = KernelCompileSpec.from_key("syn.c64.m8.onewarp." + name, 1, (digest, k))
            compiled.append(b12x_compile(cls(k), *views, output_view, cutlass.Int32(8), current_cuda_stream(), compile_spec=spec))
        graphs = []
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        # Warm-up with valid deterministic bytes before graph capture.
        packed, activation, ws, xs, _ = data(k, 8, 0, "signed")
        for dest, value in zip(inputs, (packed, activation, ws, xs)):
            dest.copy_(torch.tensor(value, dtype=dest.dtype))
        torch.cuda.synchronize(device)
        for fn, outv in zip(compiled, ov):
            with torch.cuda.stream(stream):
                fn(*views, outv, cutlass.Int32(8), current_cuda_stream())
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                fn(*views, outv, cutlass.Int32(8), current_cuda_stream())
            graphs.append(graph)
        # Graphs capture fixed valid=8; tail variants below use eager launch with dynamic Int32.
        for valid in range(9):
            for generation in range(2):
                for pattern in ("zero", "signed", "cancellation", "onehot"):
                    packed, activation, ws, xs, ref = data(k, valid, generation, pattern)
                    for dest, value in zip(inputs, (packed, activation, ws, xs)):
                        dest.copy_(torch.tensor(value, dtype=dest.dtype))
                    before = [x.clone() for x in inputs]
                    for x in raw:
                        x.fill_(sentinel)
                    torch.cuda.synchronize(device)
                    for fn, outv in zip(compiled, ov):
                        with torch.cuda.stream(stream):
                            fn(*views, outv, cutlass.Int32(valid), current_cuda_stream())
                    stream.synchronize()
                    results = [metric(x, ref, valid) for x in outputs]
                    guards = all(bool(torch.all(x[:16] == sentinel) & torch.all(x[-16:] == sentinel)) for x in raw)
                    tails = all(bool(torch.all(x[:, valid:] == sentinel)) for x in outputs)
                    immutable = all(bool(torch.equal(x, y)) for x, y in zip(inputs, before))
                    cross = bool(torch.equal(outputs[0][:, :valid], outputs[1][:, :valid]))
                    exact = pattern not in ("zero", "cancellation") or all(x["max_abs"] == 0 for x in results)
                    ok = guards and tails and immutable and exact and all(x["passed"] for x in results)
                    record = {"k": k, "valid": valid, "generation": generation, "pattern": pattern, "metrics": results,
                              "output_guards": guards, "tail_untouched": tails, "input_immutable": immutable,
                              "cross_bit_exact": cross, "passed": ok, "mode": "eager"}
                    with (out / "cases.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    records.append(record)
                    if not ok:
                        raise RuntimeError("M8 numeric gate failed: " + json.dumps(record))
        # Changed bytes/scales on the same captured input/output addresses.
        for generation in (2, 3, 4):
            packed, activation, ws, xs, ref = data(k, 8, generation, "signed")
            for dest, value in zip(inputs, (packed, activation, ws, xs)):
                dest.copy_(torch.tensor(value, dtype=dest.dtype))
            for x in raw:
                x.fill_(sentinel)
            torch.cuda.synchronize(device)
            for graph in graphs:
                with torch.cuda.stream(stream):
                    graph.replay()
            stream.synchronize()
            results = [metric(x, ref, 8) for x in outputs]
            guards = all(bool(torch.all(x[:16] == sentinel) & torch.all(x[-16:] == sentinel)) for x in raw)
            record = {"mode": "graph", "k": k, "valid": 8, "generation": generation, "metrics": results, "output_guards": guards,
                      "passed": guards and all(x["passed"] for x in results)}
            with (out / "cases.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            records.append(record)
            if not record["passed"]:
                raise RuntimeError("changed-input graph gate failed")
        del graphs, compiled, inputs, outputs, views, ov, raw
        torch.cuda.synchronize(device)
    summary = {"passed": True, "cases": len(records), "physical_gpu": args.device,
               "instruction_only": True, "model_quality_established": False, "performance_claim": False,
               "manifest": manifest, "torch": torch.__version__, "device": torch.cuda.get_device_name(device)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        raise

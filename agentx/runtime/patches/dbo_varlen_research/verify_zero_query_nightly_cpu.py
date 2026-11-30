# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for exact live query coverage and initialized padded output."""
from __future__ import annotations

import argparse
import ast
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace
import sys
import textwrap

from zero_query_nightly import SOURCE_SHA256, forward_sparse_nonempty


class TensorView:
    def __init__(self, data, start=0, stop=None):
        self.data = data
        self.start = start
        self.stop = len(data) if stop is None else stop
        self.shape = (self.stop - self.start, 1, 1)

    def __getitem__(self, key):
        assert isinstance(key, slice)
        start, stop, stride = key.indices(self.shape[0])
        assert stride == 1
        return TensorView(self.data, self.start + start, self.start + stop)

    def zero_(self):
        self.data[self.start:self.stop] = [0.0] * self.shape[0]
        return self


class BackendSpy:
    def __init__(self, metadata):
        self.metadata = metadata
        self.calls = []
        self.writes = []

    def run(self, kind, q, output, swa_metadata):
        assert swa_metadata is self.metadata
        if q.shape[0] == 0:
            raise RuntimeError("zero-token attention was dispatched")
        count = self.metadata.num_decode_tokens if kind == "decode" else self.metadata.num_prefill_tokens
        assert q.shape[0] >= count and output.shape[0] >= count
        self.calls.append((kind, q.start, q.start + count))
        for i in range(count):
            row = output.start + i
            assert row not in self.writes, "live query written twice"
            self.writes.append(row)
            output.data[row] = q.data[q.start + i] + (200 if kind == "decode" else 100)

    def _forward_decode(self, *, q, output, swa_metadata, **kwargs):
        self.run("decode", q, output, swa_metadata)

    def _forward_prefill(self, *, q, output, swa_metadata, **kwargs):
        self.run("prefill", q, output, swa_metadata)


def original_dispatch(source):
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DeepseekV4FlashInferSM120Attention")
    fn = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_forward_sparse_impl")
    text = textwrap.dedent("\n".join(source.splitlines()[fn.lineno - 1:fn.end_lineno]))
    ns = {}
    exec("from __future__ import annotations\n" + text, ns)
    return ns["_forward_sparse_impl"]


def run_case(function, num_decodes, num_prefills, decode_tokens, prefill_tokens, padded):
    meta = SimpleNamespace(num_decodes=num_decodes, num_prefills=num_prefills,
                           num_decode_tokens=decode_tokens, num_prefill_tokens=prefill_tokens)
    before = vars(meta).copy()
    q = TensorView([float(i + 1) for i in range(padded)])
    output = TensorView([float("nan")] * padded)
    backend = BackendSpy(meta)
    function(backend, q, output, object(), meta, object(), object(), False)
    assert vars(meta) == before, "request or token metadata was mutated"
    return backend, output.data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.read_text()
    assert sha256(source.encode()).hexdigest() == SOURCE_SHA256
    before = set(sys.modules)
    old = original_dispatch(source)
    try:
        run_case(old, 1, 0, 0, 0, 8)
    except RuntimeError as exc:
        assert "zero-token" in str(exc)
    else:
        raise AssertionError("original empty decode dispatch was not reproduced")
    cases = [
        (1, 0, 0, 0, 8),       # observed eager trailing microbatch
        (128, 0, 0, 0, 32),    # static request coverage, no active token extent
        (0, 4, 0, 0, 8),       # empty prefill request placeholders
        (1, 0, 0, 0, 0),       # truly empty tensor extent
        (5, 1, 0, 4, 8),       # zero-query decode prefix + live prefill
        (1, 4, 2, 0, 8),       # live decode + empty prefill request suffix
        (2, 2, 3, 7, 16),      # mixed live tokens plus graph/DP padding
        (1, 0, 2, 0, 2),       # ordinary decode
        (0, 1, 0, 7, 7),       # ordinary prefill
        (16, 0, 16, 0, 16),    # FULL static padded extent stays dispatched
    ]
    results = []
    for case in cases:
        backend, output = run_case(forward_sparse_nonempty, *case)
        nd, np, dt, pt, padded = case
        expected = [float(i + 1 + (200 if i < dt else 100)) for i in range(dt + pt)] + [0.0] * (padded - dt - pt)
        assert output == expected
        assert sorted(backend.writes) == list(range(dt + pt)), "a live query was omitted"
        assert all(math.isfinite(value) for value in output)
        if (nd == 0 or dt > 0) and (np == 0 or pt > 0) and dt + pt > 0:
            baseline, old_output = run_case(old, *case)
            assert old_output[:dt + pt] == output[:dt + pt]
            assert baseline.calls == backend.calls
        results.append({"request_counts": [nd, np], "token_counts": [dt, pt],
                        "padded_extent": padded, "calls": backend.calls,
                        "live_rows_written": len(backend.writes), "padding_zeroed": True})
    for bad in [(1,0,-1,0,8), (1,1,4,5,8), (0,0,1,0,8), (0,0,0,1,8)]:
        try:
            run_case(forward_sparse_nonempty, *bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"invalid counts accepted: {bad}")
    assert not any(n == "torch" or n.startswith("torch.") or n == "vllm" or n.startswith("vllm.") for n in set(sys.modules) - before)
    print(json.dumps({"status":"PASS", "original_zero_query_dispatch_reproduced": True,
                      "valid_cases": results, "invalid_cases_rejected": 4,
                      "metadata_unchanged": True, "gpu_validation":"NOT_RUN"}, indent=2))


if __name__ == "__main__":
    main()

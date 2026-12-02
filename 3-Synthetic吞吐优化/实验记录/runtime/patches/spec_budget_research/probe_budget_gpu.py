"""Bounded, opt-in single-GPU native admission and adaptive metadata canary.

This is NOT a full-model quality/throughput result. Parent owns when to run it.
Only CUDA_VISIBLE_DEVICES in the task's assigned physical set 4,5,6,7 is accepted.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np


def expected_admission(probabilities, capacities, budget):
    survival = np.cumprod(probabilities.astype(np.float32), axis=1, dtype=np.float32)
    eligible = [(float(survival[r, k]), r, k)
                for r, cap in enumerate(capacities) for k in range(int(cap))]
    # Native float-bit threshold ranking breaks ties in request, then step order.
    eligible.sort(key=lambda x: (-x[0], x[1], x[2]))
    result = np.zeros(len(capacities), dtype=np.int32)
    for _, r, _ in eligible[:budget]:
        result[r] += 1
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-gpu", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("Pass --run-gpu after the parent allocates an idle task3 GPU")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(visible) != 1 or visible[0] not in {"4", "5", "6", "7"}:
        parser.error("This bounded canary requires exactly one assigned GPU (physical 4–7)")

    import torch
    import vllm
    from vllm.triton_utils import triton
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive
    from vllm.v1.attention.ops.metadata import _indexer_decode_metadata_kernel
    from continuous_budget_nightly import verify_sources
    from online_timing import OnlineTimingRing, BatchTimingInfo
    from budget_policy import Route

    verify_sources(Path(vllm.__file__).resolve().parent)
    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("This canary targets the actual task3 SM120 device")
    device = torch.device("cuda", 0)
    reqs, steps, columns, padded_tokens = 4, 3, 3, 16
    state = NS(device=device, num_speculative_steps=steps, max_num_reqs=reqs,
               max_num_batched_tokens=32)
    query = torch.zeros(reqs + 1, dtype=torch.int32, device=device)
    manager = adaptive.AdaptiveVerificationManager(state, query, 1, 32)
    ids = list("abcd")
    idx = torch.arange(reqs, dtype=torch.int64, device=device)
    local_tp = NS(broadcast=lambda tensor, src: tensor)
    old_group = adaptive.get_tp_group
    # This isolated single-GPU kernel test does not initialize EP/DP or claim
    # distributed verification. The full-model worker retains the real TP group.
    adaptive.get_tp_group = lambda: local_tp
    admission_cases = []
    try:
        for conf in (np.full((4, 3), 0.8, np.float32),
                     np.array([[0.1, 0.1, 0.1], [0.99, 0.99, 0.99],
                               [0.9, 0.9, 0.9], [0.4, 0.4, 0.4]], np.float32),
                     np.ones((4, 3), np.float32)):
            manager._confidence_probs.copy_(torch.from_numpy(conf).to(device))
            for capacities in (np.full(4, 3), np.array([1, 3, 0, 2])):
                for budget in sorted({0, 1, int(capacities.sum()) // 2,
                                      max(0, int(capacities.sum()) - 1), int(capacities.sum())}):
                    manager._batch_budget = (
                        dict(zip(ids, map(int, capacities))), dict.fromkeys(ids, 1), budget)
                    logits, qsl, total, _ = manager.reallocate_drafts(ids, idx)
                    expected = expected_admission(conf, capacities, budget)
                    actual = manager._batch_draft_capacity[:reqs].cpu().numpy()
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(qsl.cpu().numpy(),
                                                  np.r_[0, np.cumsum(expected + 1)])
                    np.testing.assert_array_equal(logits.cpu().numpy(), qsl.cpu().numpy())
                    assert total == budget
                    admission_cases.append({"capacity": capacities.tolist(), "budget": budget,
                                            "admitted": actual.tolist()})
    finally:
        adaptive.get_tp_group = old_group

    # Capture the actual native metadata kernel once; replay several different
    # device query distributions in the same bucket. CPU placeholder splits need
    # only match decode/prefill totals, never individual request lengths.
    qsl = torch.zeros(reqs + 1, dtype=torch.int32, device=device)
    seq = torch.tensor([128004, 127004, 126004, 125004], dtype=torch.int32, device=device)
    blocks = torch.arange(reqs * columns, dtype=torch.int32, device=device).view(reqs, columns)
    out_seq = torch.full((padded_tokens,), -99, dtype=torch.int32, device=device)
    out_blocks = torch.full((padded_tokens, columns), -99, dtype=torch.int32, device=device)
    out_lens = torch.full((padded_tokens,), -99, dtype=torch.int32, device=device)
    out_indices = torch.full((padded_tokens,), -99, dtype=torch.int32, device=device)
    per_req = torch.full((reqs,), -99, dtype=torch.int32, device=device)
    def metadata():
        _indexer_decode_metadata_kernel[(padded_tokens,)](
            qsl, seq, blocks, out_seq, out_blocks, out_lens, out_indices, per_req,
            reqs, padded_tokens, padded_tokens, blocks.stride(0), out_blocks.stride(0),
            BLOCK_COLS=columns)
    qsl.copy_(torch.tensor([0, 1, 5, 9, 10], dtype=torch.int32, device=device))
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3): metadata()
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph): metadata()
    metadata_cases = []
    seq_cpu, blocks_cpu = seq.cpu().numpy(), blocks.cpu().numpy()
    for lens in ([1, 4, 4, 1], [4, 1, 1, 4], [3, 3, 2, 2], [1, 1, 1, 1]):
        starts = np.r_[0, np.cumsum(lens)].astype(np.int32)
        qsl.copy_(torch.from_numpy(starts).to(device))
        graph.replay()
        expected_seq = np.zeros(padded_tokens, np.int32)
        expected_blocks = np.zeros((padded_tokens, columns), np.int32)
        expected_index = np.arange(padded_tokens, dtype=np.int32) - starts[-1] + reqs
        for r, length in enumerate(lens):
            for offset in range(length):
                t = starts[r] + offset
                expected_seq[t] = seq_cpu[r] - length + offset + 1
                expected_blocks[t] = blocks_cpu[r]
                expected_index[t] = r
        np.testing.assert_array_equal(out_seq.cpu().numpy(), expected_seq)
        np.testing.assert_array_equal(out_blocks.cpu().numpy(), expected_blocks)
        np.testing.assert_array_equal(out_indices.cpu().numpy(), expected_index)
        np.testing.assert_array_equal(out_lens.cpu().numpy(), np.ones(padded_tokens))
        np.testing.assert_array_equal(per_req.cpu().numpy(), lens)
        metadata_cases.append({"device_lengths": lens, "same_graph_bucket": padded_tokens})

    ring = OnlineTimingRing(lambda: torch.cuda.Event(enable_timing=True), sample_every=1, capacity=1)
    info = BatchTimingInfo(Route("FULL", 16, 4), 10, 4, 128000, False)
    x = torch.ones(2048, device=device)
    ring.target_start(info)
    x.mul_(2); ring.target_end()
    x.add_(1); ring.draft_start()
    x.mul_(3); ring.draft_end()
    # Explicit end-of-canary synchronization, never part of the live ring.
    torch.cuda.synchronize()
    samples = ring.poll()
    assert len(samples) == 1 and samples[0].target_ms >= 0
    report = {"ok": True, "physical_gpu": visible[0],
              "device": torch.cuda.get_device_name(0),
              "native_admission_cases": len(admission_cases),
              "metadata_graph_replays": metadata_cases,
              "real_event_sample": samples[0].__dict__ | {"route": samples[0].route.__dict__},
              "full_model_quality_validated": False, "throughput_validated": False,
              "distributed_groups_validated": False}
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

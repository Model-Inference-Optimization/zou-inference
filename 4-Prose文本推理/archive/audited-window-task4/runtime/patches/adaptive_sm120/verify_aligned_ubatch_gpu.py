# SPDX-License-Identifier: Apache-2.0
"""Opt-in CUDA storage/graph canary; no model load, service or vLLM imports.

Default is NOT_RUN. Run only after the selected physical GPU 4..7 is idle.
Uses the actual transformed prepare() and actual slice_model_inputs() bodies;
attention metadata builders and the model consumer are isolated test doubles.
This checks CUDA storage/replay contracts, not end-to-end attention correctness.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
import traceback

import aligned_ubatch_inputs as overlay
from verify_aligned_ubatch_cpu import Batch, Runner, extract_method


def idle_gpu_uuid(index):
    command = ["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
               "--format=csv,noheader,nounits"]
    rows = list(csv.reader(subprocess.check_output(command, text=True, timeout=10).splitlines()))
    row = next(row for row in rows if int(row[0]) == index)
    uuid = row[1].strip()
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, timeout=10)
    active = [r[1].strip() for r in csv.reader(processes.splitlines()) if r and r[0].strip() == uuid]
    if active or int(row[2]) > 512 or int(row[3]) != 0:
        raise RuntimeError(f"GPU {index} is not idle: PIDs={active}, memory_MiB={row[2].strip()}, utilization={row[3].strip()}")
    return uuid


def run(args, source, uuid):
    # UUID selection avoids confusing physical nvidia-smi IDs with CUDA ordinals.
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid
    import torch

    device = torch.device("cuda:0")
    overlay._torch = torch
    runner = Runner()
    runner.num_ubatches, runner.device = 2, device
    runner.model_state = SimpleNamespace(rope_state=None)
    runner.kv_cache_config = SimpleNamespace(kv_cache_groups=list(range(args.kv_groups)))
    runner.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v4")),
        parallel_config=SimpleNamespace(),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=39),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=32))
    overlay.allocate_lane_buffers(runner)
    original_ptrs = [t.data_ptr() for t in runner._task3_positions + runner._task3_slots]
    # 39 also exercises a source KV-group row stride that is not 64B aligned.
    count = 39
    full = torch.arange(count, dtype=torch.int64, device=device)
    slots = torch.arange(args.kv_groups * count, dtype=torch.int64, device=device).reshape(args.kv_groups, count)
    model_inputs = {"positions": full, "input_ids": full,
                    "inputs_embeds": None, "intermediate_tensors": None}
    ns = {}
    exec("from __future__ import annotations\n" + extract_method(source, None, "slice_model_inputs"), ns)
    original_slice = ns["slice_model_inputs"]
    slices, seen = [], {}

    def metadata(batch, mode, tables, mappings, *unused, **kwargs):
        lane = kwargs["ubatch_idx"]
        assert batch.positions.data_ptr() % 64 == 0
        assert all(mappings[group].data_ptr() % 64 == 0 for group in range(args.kv_groups))
        seen[lane] = {"positions": batch.positions, "slots": mappings}
        return seen[lane]

    runner.model_state.prepare_attn = metadata
    runner.ubatch_query_start_loc = [None, None]
    runner.ubatch_seq_lens = [None, None]
    runner.ubatch_dcp_local_seq_lens = [None, None]
    runner.dcp_size, runner.dcp_rank, runner.cp_interleave = 1, 0, 1
    runner.attn_groups = []
    runner._make_forward_contexts = lambda *values: values
    env = {
        "CUDAGraphMode": SimpleNamespace(NONE="NONE"),
        "create_ubatch_slices": lambda *unused: slices,
        "_slice_input_batch": lambda batch, sl, *a, **kw: Batch(batch.positions[sl.token_slice]),
        "_task3_alignment_prepare_source": overlay.prepare_source,
        "_task3_alignment_lane_input": overlay.align_lane_input,
        "_task3_alignment_lane_slots": overlay.align_lane_slots,
        "build_slot_mappings_by_layer": lambda *values: values,
        "UBatchState": SimpleNamespace,
    }
    exec("from __future__ import annotations\n" + overlay.rewrite_prepare(
        extract_method(source, "UBatchRunner", "prepare")), env)
    tables = (torch.zeros((2, 3), dtype=torch.int32, device=device),)
    cases = []
    for boundary in range(1, 8):
        slices[:] = [SimpleNamespace(token_slice=slice(0, boundary), request_slice=slice(0, 1)),
                     SimpleNamespace(token_slice=slice(boundary, count), request_slice=slice(1, 2))]
        out_positions = [torch.empty(sl.token_slice.stop - sl.token_slice.start,
                                     dtype=torch.int64, device=device) for sl in slices]
        out_slots = [torch.empty((args.kv_groups, out.numel()), dtype=torch.int64, device=device)
                     for out in out_positions]

        def prepare():
            seen.clear()
            env["prepare"](runner, Batch(full), tables, slots)
            assert sorted(seen) == [0, 1]

        def consume():
            for lane, sl in enumerate(slices):
                inputs = overlay.slice_aligned_model_inputs(original_slice, model_inputs, sl.token_slice)
                assert inputs["positions"] is seen[lane]["positions"]
                out_positions[lane].copy_(inputs["positions"])
                out_slots[lane].copy_(seen[lane]["slots"])

        prepare()
        # Warm up the copy consumers on a side stream before graph capture.
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            consume()
        torch.cuda.current_stream(device).wait_stream(stream)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            consume()
        for step in range(3):
            full.add_(1000)
            slots.add_(10000)
            source_positions, source_slots = full.clone(), slots.clone()
            # Exactly like FULL replay: refresh prepare outside the captured graph.
            prepare()
            graph.replay()
            torch.cuda.synchronize(device)
            assert original_ptrs == [t.data_ptr() for t in runner._task3_positions + runner._task3_slots]
            assert torch.equal(full, source_positions) and torch.equal(slots, source_slots)
            for lane, sl in enumerate(slices):
                assert torch.equal(out_positions[lane], full[sl.token_slice])
                assert torch.equal(out_slots[lane], slots[:, sl.token_slice])
                assert seen[lane]["positions"].data_ptr() == runner._task3_positions[lane].data_ptr()
                assert seen[lane]["slots"].data_ptr() == runner._task3_slots[lane].data_ptr()
        cases.append({"lane1_offset": boundary,
                      "original_position_mod64": full[boundary:].data_ptr() % 64,
                      "staged_position_mod64": seen[1]["positions"].data_ptr() % 64,
                      "slot_row_mod64": [[seen[lane]["slots"][g].data_ptr() % 64
                                          for g in range(args.kv_groups)] for lane in range(2)],
                      "graph_replays": 3})
    return {"status": "PASS", "physical_gpu": args.gpu, "gpu_uuid": uuid,
            "device_name": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
            "source_sha256": overlay.SOURCE_SHA256,
            "overlay_sha256": sha256(Path(overlay.__file__).read_bytes()).hexdigest(),
            "kv_groups": args.kv_groups, "tokens": count, "cases": cases,
            "persistent_addresses": True, "model_metadata_shared_positions": True,
            "real_prepare_and_slice_bodies": True, "refresh_before_graph_replay": True,
            "scope": "CUDA buffer/graph contract only; no attention/model numerical validation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Explicitly permit a tiny GPU canary")
    parser.add_argument("--gpu", type=int, choices=range(4, 8), help="Physical nvidia-smi GPU index")
    parser.add_argument("--kv-groups", type=int, default=3)
    parser.add_argument("--source", type=Path, default=Path(
        "/home/zoujiarui/aiinfra/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/ubatch_utils.py"))
    parser.add_argument("--output", type=Path, help="New JSON output path inside task3")
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({"status": "NOT_RUN", "gpu_touched": False,
                          "requires": "--run --gpu {4,5,6,7} --output NEW_TASK3_RESULT.json"}))
        return
    if args.gpu is None or args.output is None or not 1 <= args.kv_groups <= 64:
        parser.error("--run requires --gpu, --output, and 1 <= --kv-groups <= 64")
    output = args.output.resolve()
    task3_root = Path(__file__).resolve().parents[3]
    if task3_root.name != "task3" or not output.is_relative_to(task3_root):
        parser.error("GPU canary and output must both be under server task3")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    if not output.parent.is_dir():
        raise FileNotFoundError(output.parent)
    source = args.source.read_text()
    if sha256(source.encode()).hexdigest() != overlay.SOURCE_SHA256:
        raise RuntimeError("vLLM ubatch source changed; review before running")
    uuid = idle_gpu_uuid(args.gpu)
    with output.open("x") as handle:
        try:
            report = run(args, source, uuid)
        except BaseException:
            json.dump({"status": "FAIL", "physical_gpu": args.gpu,
                       "traceback": traceback.format_exc()}, handle, indent=2)
            raise
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

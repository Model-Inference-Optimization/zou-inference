#!/usr/bin/env python3
"""Explicit CPU-interpreter or GPU correctness probe; never installs overlay."""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import json
import math
import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[2]
sys.path.insert(0, str(PACKAGE.parent))
import torch
from workspace_reuse_20261114.pool import ScratchPool
from workspace_reuse_20261114.qnorm_candidate import qnorm_rope_out, reference_qnorm_rope, split_qnorm_kv_out, native_context_kv_only

SHAPES = (1, 128, 1137, 4220, 8056, 8192)


def phase_cache(max_pos, device):
    inv = torch.exp(-torch.arange(32, dtype=torch.float32, device=device) * (math.log(10000.0) / 32))
    angles = torch.arange(max_pos, dtype=torch.float32, device=device)[:, None] * inv[None, :]
    return torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()


def cpu_probe():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("CPU probe requires TRITON_INTERPRET=1; it never launches GPU kernels")
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(2)
    torch.manual_seed(70031)
    cache = phase_cache(256, "cpu")
    cases = []
    for n, heads in ((1, 3), (3, 64), (17, 3), (17, 64)):
        q = torch.randn(n, heads, 512, dtype=torch.bfloat16)
        positions = (torch.arange(n, dtype=torch.int64) * 11 + 7) % 256
        before = q.clone()
        out = torch.full((n, 64, 512), float("nan"), dtype=torch.bfloat16)
        qnorm_rope_out(q, positions, cache, out, 1e-6)
        ref = reference_qnorm_rope(q, positions, cache, 64, 1e-6)
        torch.testing.assert_close(out, ref, atol=0.03125, rtol=0.015625)
        assert torch.equal(q, before)
        assert torch.count_nonzero(out[:, heads:]).item() == 0
        cases.append(dict(rows=n, live_heads=heads, padded_heads=64,
                          max_abs_error=float((out.float()-ref.float()).abs().max()),
                          input_unmodified=True, padding_zero=True))
    # Explicitly exercise active-output isolation and reuse after consumer end.
    pool = ScratchPool(max_cached_bytes=16*64*512*2*4, max_slots_per_key=2)
    kwargs = dict(shape=(3,64,512), dtype=torch.bfloat16, device="cpu", capacity_shape=(16,64,512))
    a=pool.acquire(("q",0,7), **kwargs); a.tensor.fill_(1)
    b=pool.acquire(("q",0,7), **kwargs); b.tensor.fill_(2)
    assert a.tensor.data_ptr()!=b.tensor.data_ptr() and torch.all(a.tensor==1)
    assert pool.acquire(("q",0,7), **kwargs) is None
    c=pool.acquire(("q",1,7), **kwargs); c.tensor.fill_(3)
    d=pool.acquire(("q",0,8), **kwargs); d.tensor.fill_(4)
    assert len({x.tensor.data_ptr() for x in (a,b,c,d)})==4
    old=a.tensor.data_ptr(); a.release()
    e=pool.acquire(("q",0,7), **kwargs)
    assert e.tensor.data_ptr()==old and torch.all(b.tensor==2)
    for x in (b,c,d,e): x.release()
    assert pool.status()["active_leases"]==0
    assert not torch.cuda.is_initialized()
    return dict(passed=True, mode="CPU Triton interpreter", gpu_actions=False,
                cuda_initialized=False, q_math_cases=cases,
                lifecycle=dict(simultaneous_outputs_distinct=True, stream_and_lane_isolated=True,
                               reuse_only_after_release=True, active_limit_falls_back=True,
                               pool=pool.status()),
                target_output_bytes={str(n):n*64*512*2 for n in SHAPES},
                native_kv_validated=False,
                limitation="CPU interpreter validates Q math and lease logic; not CUDA codegen, native KV-only execution, CUDA Graph, cross-stream events or performance.")


def gpu_probe(args):
    visible=os.environ.get("CUDA_VISIBLE_DEVICES", "")
    physical={int(s.strip()) for s in visible.split(",") if s.strip().isdigit()}
    if not physical or not physical <= {4,5,6,7}:
        raise RuntimeError("GPU probe requires explicit CUDA_VISIBLE_DEVICES limited to physical 4,5,6,7")
    if os.environ.get("TRITON_INTERPRET") == "1":
        raise RuntimeError("Unset TRITON_INTERPRET for the explicit GPU probe")
    torch.cuda.set_device(args.device_index)
    device=torch.device("cuda",args.device_index)
    binary=Path(torch.__file__).parents[1]/"vllm"
    torch.ops.load_library(str(next(binary.glob("_C*.so"))))
    native=torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    torch.manual_seed(70031)
    cache=phase_cache(132100,device)
    rows=tuple(map(int,args.shapes.split(",")))
    if any(n not in SHAPES for n in rows):
        raise ValueError("Use measured target rows only")
    cases=[]
    for n in rows:
        for heads in (64,63):
            # Q input, preserved clone, reference output, caller output plus KV.
            required=n*64*512*2*4+128*1024**2
            free,_=torch.cuda.mem_get_info(device)
            if free<required:
                raise RuntimeError(f"Probe requires ~{required/1024**3:.2f} GiB free for N={n}; currently {free/1024**3:.2f} GiB. Do not stop another task automatically.")
            q=torch.randn(n,heads,512,dtype=torch.bfloat16,device=device)
            original_q=q.clone()
            kv=torch.randn(n,512,dtype=torch.bfloat16,device=device)
            original_kv=kv.clone()
            positions=(torch.arange(n,dtype=torch.int64,device=device)+126976)%132100
            # Both real negative slots and a shorter mapping (DP padding).
            slot_rows=n if n==1 else n-max(1,min(3,n//4))
            slots=torch.arange(slot_rows,dtype=torch.int64,device=device)
            slots[::17]=-1
            block_size=256
            blocks=(max(1,slot_rows)+block_size-1)//block_size+1
            cache_ref=torch.full((blocks,block_size*584),0x5A,dtype=torch.uint8,device=device)
            cache_new=cache_ref.clone()
            cache_context_only=cache_ref.clone()
            ref=native(q,kv,cache_ref,slots,positions,cache,64,1e-6,block_size)
            out=torch.full((n,64,512),float("nan"),dtype=torch.bfloat16,device=device)
            split_qnorm_kv_out(q,kv,cache_new,slots,positions,cache,out,1e-6,block_size,native)
            native_context_kv_only(kv,cache_context_only,slots,positions,cache,1e-6,block_size,native)
            torch.cuda.synchronize(device)
            diff=(out.float()-ref.float()).abs()
            record=dict(rows=n,live_heads=heads,padded_heads=64,slot_rows=slot_rows,
                        negative_slots=int((slots<0).sum()),
                        max_abs_error=float(diff.max()),mean_abs_error=float(diff.mean()),
                        kv_cache_bitwise_equal=bool(torch.equal(cache_ref,cache_new)),
                        kv_view_only_cache_bitwise_equal=bool(torch.equal(cache_ref,cache_context_only)),
                        q_input_unmodified=bool(torch.equal(q,original_q)),
                        kv_input_unmodified=bool(torch.equal(kv,original_kv)),
                        padded_heads_zero=bool(torch.count_nonzero(out[:,heads:]).item()==0))
            torch.testing.assert_close(out,ref,atol=0.03125,rtol=0.015625)
            assert all(record[k] for k in ("kv_cache_bitwise_equal","kv_view_only_cache_bitwise_equal","q_input_unmodified","kv_input_unmodified","padded_heads_zero")),record
            cases.append(record)
            print(json.dumps(record),flush=True)
            del q,original_q,kv,original_kv,positions,slots,cache_ref,cache_new,cache_context_only,ref,out,diff
            gc.collect()
    return dict(passed=True,mode="explicit GPU correctness probe",gpu_actions=True,
                physical_visible=visible,logical_device=args.device_index,cases=cases,
                performance_claim=False,
                limitation="Does not validate full-model logits, CUDA Graph bypass or formal C128 throughput.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-only",action="store_true")
    mode.add_argument("--gpu",action="store_true")
    parser.add_argument("--device-index",type=int,default=0)
    parser.add_argument("--shapes",default=",".join(map(str,SHAPES)))
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out=args.output_dir or ROOT/"results"/("qnorm-candidate-"+("cpu-" if args.cpu_only else "gpu-")+stamp)
    out.mkdir(parents=True,exist_ok=False)
    try:
        result=cpu_probe() if args.cpu_only else gpu_probe(args)
    except Exception as exc:
        (out/"failure.json").write_text(json.dumps(dict(passed=False,error=repr(exc)),indent=2))
        raise
    (out/"evidence.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(evidence=str(out/"evidence.json"),**result),indent=2))


if __name__=="__main__":
    main()

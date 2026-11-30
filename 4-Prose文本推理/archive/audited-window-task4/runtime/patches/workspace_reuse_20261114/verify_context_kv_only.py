#!/usr/bin/env python3
"""Opt-in native DSpark context KV-only correctness gate; no service changes."""
from __future__ import annotations
import argparse
import datetime as dt
import gc
import json
import os
from pathlib import Path
import sys

PACKAGE=Path(__file__).resolve().parent
ROOT=PACKAGE.parents[2]
sys.path.insert(0,str(PACKAGE.parent))
import torch
from workspace_reuse_20261114.qnorm_candidate import native_context_kv_only


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu",action="store_true",required=True)
    parser.add_argument("--device-index",type=int,default=0)
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","")
    physical={int(x.strip()) for x in visible.split(",") if x.strip().isdigit()}
    if not physical or not physical<={4,5,6,7}:
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES explicitly to allowed physical GPU 4-7")
    torch.cuda.set_device(args.device_index)
    device=torch.device("cuda",args.device_index)
    libroot=Path(torch.__file__).parents[1]/"vllm"
    torch.ops.load_library(str(next(libroot.glob("_C*.so"))))
    native=torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
    torch.manual_seed(731)
    stamp=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out=args.output_dir or ROOT/"results"/("context-kv-only-gpu-"+stamp)
    out.mkdir(parents=True,exist_ok=False)
    cases=[]
    try:
        maxpos=132100
        phase=torch.arange(maxpos,dtype=torch.float32,device=device)[:,None] * torch.exp(-torch.arange(32,dtype=torch.float32,device=device)[None,:]*(9.210340371976184/32))
        cos=torch.cat((phase.cos(),phase.sin()),dim=1).contiguous()
        del phase
        for n in (1,128,1137,4220,8056,8192):
            for mode in ("full-positive", "short-negative"):
                needed=n*64*512*2*2+128*1024**2
                free,_=torch.cuda.mem_get_info(device)
                if free<needed:
                    raise RuntimeError(f"Need about {needed/1024**3:.2f}GiB free for N={n}; have {free/1024**3:.2f}GiB; do not stop unrelated work")
                kv=torch.randn(n,512,dtype=torch.bfloat16,device=device)
                preserved_kv=kv.clone()
                positions=(torch.arange(n,dtype=torch.int64,device=device)+126976)%maxpos
                preserved_positions=positions.clone()
                count=n if mode=="full-positive" else max(0,n-3)
                slots=torch.arange(count,dtype=torch.int64,device=device)
                if mode=="short-negative" and count:
                    slots[::17]=-1
                preserved_slots=slots.clone()
                block=256
                blocks=(max(1,count)+block-1)//block+1
                ref_cache=torch.full((blocks,block*584),0xA5,dtype=torch.uint8,device=device)
                new_cache=ref_cache.clone()
                # Exact previous DSpark uint8 branch: dummy BF16 64-head Q;
                # its padded Q output is discarded and never inspected.
                dummy_q=torch.zeros(n,64,512,dtype=kv.dtype,device=device)
                discarded=native(dummy_q,kv,ref_cache,slots,positions,cos,64,1e-6,block)
                native_context_kv_only(kv,new_cache,slots,positions,cos,1e-6,block,native)
                torch.cuda.synchronize(device)
                record=dict(rows=n,mode=mode,slot_rows=count,
                            negative_slots=int((slots<0).sum()),
                            cache_bitwise_equal=bool(torch.equal(ref_cache,new_cache)),
                            kv_unmodified=bool(torch.equal(kv,preserved_kv)),
                            positions_unmodified=bool(torch.equal(positions,preserved_positions)),
                            slots_unmodified=bool(torch.equal(slots,preserved_slots)),
                            candidate_dummy_aliases_kv=True,
                            removed_dummy_and_qout_bytes=n*64*512*2*2)
                assert all(record[k] for k in ("cache_bitwise_equal","kv_unmodified","positions_unmodified","slots_unmodified")),record
                cases.append(record)
                (out/"cases.partial.json").write_text(json.dumps(cases,indent=2))
                print(json.dumps(record),flush=True)
                del kv,preserved_kv,positions,preserved_positions,slots,preserved_slots,ref_cache,new_cache,dummy_q,discarded
                gc.collect()
        result=dict(passed=True,purpose="native KV-only correctness gate; not formal score",
                    physical_visible=visible,logical_device=args.device_index,
                    cases=cases,all_native_kv_bitwise_equal=True,
                    no_q_scratch_math_enabled=True,overlay_installed=False,
                    limitations="This gate checks native KV output and input immutability; full-model performance/Graph replay still require service validation.")
        (out/"evidence.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(dict(evidence=str(out/"evidence.json"),passed=True,cases=len(cases))))
    except Exception as exc:
        (out/"failure.json").write_text(json.dumps(dict(passed=False,error=repr(exc)),indent=2))
        raise


if __name__=="__main__":main()

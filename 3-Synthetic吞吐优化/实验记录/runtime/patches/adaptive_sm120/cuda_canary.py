"""Opt-in GPU canary. Never starts a service or reads model weights.

Verifies native SM120 varlen DeepGEMM with production metadata and changing
graph inputs, plus DBO static request coverage. This is a component canary,
not full-model/actual-threaded-DBO acceptance or a throughput benchmark.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
from pathlib import Path


def run(contexts, replays, output):
    import numpy as np
    import torch
    import adaptive_sm120 as overlay
    from verify_cpu_contract import config, make_batch
    from vllm import _custom_ops as ops
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.utils.deep_gemm import fp8_fp4_paged_mqa_logits, get_num_sms
    from vllm.v1.worker.gpu import ubatch_utils as ub
    if torch.cuda.get_device_capability() != (12, 0):
        raise RuntimeError("this canary is scoped to SM120")
    overlay.install(enable_dbo=True)
    if get_num_sms() != torch.cuda.get_device_properties(0).multi_processor_count:
        raise RuntimeError("canary requires full-SM DeepGEMM metadata; set task3 DBO comm SMS=0")
    torch.manual_seed(20261112)
    report=[]
    patterns=[(1,1,1,1),(3,1,0,5),(6,1,1,1),(1,1,1,6),(1,6,1,1),(1,1,6,1)]
    for uncompressed_context in contexts:
        if uncompressed_context%256:
            raise ValueError("contexts must be divisible by 256")
        cfg=config();cfg.model_config.max_model_len=uncompressed_context
        cls=indexer.DeepseekV4IndexerBackend.get_builder_cls()
        spec=MLAAttentionSpec(block_size=256,num_kv_heads=1,head_size=128,dtype=torch.uint8,
                              tokens_per_state=4,alignment=512,model_version="deepseek_v4")
        compressed_context=uncompressed_context//4
        blocks_per_req=compressed_context//64
        block_table=torch.arange(4*blocks_per_req,device="cuda",dtype=torch.int32).roll(3).reshape(4,blocks_per_req)
        builder=cls(kv_cache_spec=spec,layer_names=["model.layers.2.attn.indexer.k_cache"],
                    vllm_config=cfg,device=torch.device("cuda"),block_table_width=blocks_per_req)
        nblocks=block_table.numel()
        cache=torch.zeros(nblocks,64,132,device="cuda",dtype=torch.uint8)
        k=torch.randn(4*compressed_context,128,device="cuda",dtype=torch.bfloat16)
        pos=torch.arange(compressed_context,device="cuda",dtype=torch.int64)
        slots=(block_table.long().index_select(1,pos//64)*64+(pos%64)).reshape(-1)
        ops.indexer_k_quant_and_cache(k,cache,slots,128,"ue8m0")
        q=torch.randn(9,1,32,128,device="cuda",dtype=torch.bfloat16).to(torch.float8_e4m3fn)
        weights=torch.rand(9,32,device="cuda",dtype=torch.float32)
        qloc=torch.tensor([0,1,2,3,4],device="cuda",dtype=torch.int32)
        lens=torch.tensor([uncompressed_context-3,uncompressed_context-11,0,uncompressed_context],device="cuda",dtype=torch.int32)
        common=CommonAttentionMetadata(
            query_start_loc=qloc,query_start_loc_cpu=torch.tensor([0,1,2,3,4],dtype=torch.int32),
            seq_lens=lens,num_reqs=4,num_actual_tokens=9,max_query_len=1,
            max_seq_len=uncompressed_context,block_table_tensor=block_table,
            slot_mapping=torch.zeros(9,device="cuda",dtype=torch.int64),
            seq_lens_cpu_upper_bound=torch.full((4,),uncompressed_context,dtype=torch.int32),
            is_prefilling=torch.zeros(4,device="cuda",dtype=torch.bool),
        )
        def call():
            metadata=builder.build(0,common)
            d=metadata.decode
            logits=fp8_fp4_paged_mqa_logits((q,None),cache.unsqueeze(-2),weights,d.seq_lens,
                                           d.block_table,d.schedule_metadata,compressed_context,
                                           clean_logits=False,indices=d.indices)
            return metadata,logits
        # Warm JITs before capture on the same known stream.
        for _ in range(3): call()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): captured,graph_logits=call()
        seq_ptr=captured.decode.seq_lens.data_ptr()
        index_ptr=captured.decode.indices.data_ptr()
        # Independent dequantization of the actual production K cache.
        raw=cache.view(nblocks,-1)
        kv=raw[:,:64*128].reshape(nblocks,64,128).view(torch.float8_e4m3fn).float()
        scale=raw[:,64*128:].contiguous().view(torch.float32).reshape(nblocks,64,1)
        logical_k=(kv*scale).index_select(0,block_table.long().flatten()).reshape(4,compressed_context,128)
        max_cosine_error=0.0
        for turn in range(replays):
            counts=patterns[turn%len(patterns)]
            offsets=np.r_[0,np.cumsum(counts)].astype(np.int32)
            qloc.copy_(torch.tensor(offsets,device="cuda"))
            # Change queries and weights so a stale graph cannot pass.
            q.copy_((torch.randn(q.shape,device="cuda",dtype=torch.bfloat16)*0.5).to(q.dtype))
            weights.uniform_(0.25,1.25)
            graph.replay()
            lengths=[];owners=[]
            full_lens=lens.cpu().tolist()
            for r,count in enumerate(counts):
                for j in range(count):
                    lengths.append((full_lens[r]-count+j+1)//4)
                    owners.append(r)
            lengths += [0]*(9-len(lengths))
            assert captured.decode.seq_lens.flatten().cpu().tolist()==lengths
            assert captured.decode.seq_lens.data_ptr()==seq_ptr and captured.decode.indices.data_ptr()==index_ptr
            assert captured.decode.indices[:len(owners)].cpu().tolist()==owners
            fresh,fresh_logits=call()
            for row,(owner,length) in enumerate(zip(owners,lengths)):
                if length<=0: continue
                reference=(torch.einsum("hd,kd->hk",q[row,0].float(),logical_k[owner,:length]).relu()*weights[row,:,None]).sum(0)
                observed=graph_logits[row,:length].float()
                cosine=float(1-torch.nn.functional.cosine_similarity(reference[None].double(),observed[None].double()).item())
                max_cosine_error=max(max_cosine_error,cosine)
                if not np.isfinite(cosine) or cosine>1e-3:
                    raise AssertionError(f"native DG oracle mismatch {cosine=}, {turn=}, {row=}")
                torch.testing.assert_close(observed,fresh_logits[row,:length].float(),rtol=0,atol=0)
        report.append({"component":"SM120 varlen indexer+DG graph","uncompressed_context":uncompressed_context,
                       "replays":replays,"max_cosine_error":max_cosine_error,"status":"pass"})

    # Capture the real UBatch helper with static all-request coverage. It must
    # preserve changing token ownership without CPU synchronization/replanning.
    batch=make_batch(device="cuda")
    token=overlay._full_request_cover.set(True)
    try:
        slices=ub.create_ubatch_slices(batch,2)
        qbuf=[torch.zeros(5,device="cuda",dtype=torch.int32) for _ in range(2)]
        sbuf=[torch.zeros(4,device="cuda",dtype=torch.int32) for _ in range(2)]
        def split():
            return [ub._slice_input_batch(batch,s,qb,sb) for s,qb,sb in zip(slices,qbuf,sbuf)]
        for _ in range(3): split()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph): captured_subs=split()
        for counts in patterns[1:]:
            q=np.r_[0,np.cumsum(counts)].astype(np.int32)
            batch.query_start_loc.copy_(torch.tensor(q,device="cuda"))
            graph.replay()
            for s,sub in zip(slices,captured_subs):
                a,b=s.token_slice.start,s.token_slice.stop
                assert sub.query_start_loc.cpu().tolist()==np.clip(q-a,0,b-a).tolist()
                full_seq=batch.seq_lens.cpu().tolist()
                expected=[(z-max(0,e-b)) if min(e,b)>max(st,a) else 0 for st,e,z in zip(q[:-1],q[1:],full_seq)]
                assert sub.seq_lens.cpu().tolist()==expected
    finally: overlay._full_request_cover.reset(token)
    report.append({"component":"DBO full-cover changed-input graph","cases":5,"status":"pass"})
    result={"status":"pass","device":torch.cuda.get_device_name(),"scope":"component canary only", "results":report}
    with Path(output).open("x") as handle:json.dump(result,handle,indent=2)
    print(json.dumps(result))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contexts",default="8192,32768,131072",help="uncompressed context lengths")
    parser.add_argument("--replays",type=int,default=12)
    parser.add_argument("--output",required=True)
    args=parser.parse_args()
    if args.replays<6:parser.error("at least six replays cover all changing layouts")
    run([int(x) for x in args.contexts.split(",")],args.replays,args.output)

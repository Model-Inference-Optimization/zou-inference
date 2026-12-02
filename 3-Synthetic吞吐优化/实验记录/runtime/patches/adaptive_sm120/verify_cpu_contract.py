"""CPU-only behavioral tests. No CUDA API is invoked or GPU initialized."""
from __future__ import annotations
from dataclasses import fields
from pathlib import Path
from types import SimpleNamespace as NS
import ast
import inspect
import json
from unittest.mock import patch

import numpy as np
import torch
import adaptive_sm120 as overlay


def config(*, adaptive=True, full=True, dbo=False):
    from vllm.config import AttentionConfig, CompilationConfig, CUDAGraphMode
    return NS(
        attention_config=AttentionConfig(sparse_mla_prefill_workspace_factor=5),
        model_config=NS(max_model_len=128, hf_config=NS(model_type="deepseek_v4")),
        scheduler_config=NS(max_num_batched_tokens=16, max_num_seqs=4),
        parallel_config=NS(decode_context_parallel_size=1, prefill_context_parallel_size=1,
                           pipeline_parallel_size=1, tensor_parallel_size=1,
                           cp_kv_cache_interleave_size=1, use_ubatching=dbo),
        compilation_config=CompilationConfig(cudagraph_mode=(CUDAGraphMode.FULL if full else CUDAGraphMode.FULL_DECODE_ONLY), max_cudagraph_capture_size=9),
        speculative_config=NS(enable_adaptive_verification=adaptive, num_speculative_tokens=3, method="dspark"),
        num_speculative_tokens=3,
    )


class Kernel:
    def __getitem__(self, grid):
        def call(q, lens, blocks, out_lens, out_blocks, decode, indices, per_req,
                 nreq, ntok, capacity, in_stride, out_stride, **kwargs):
            q = q.tolist()
            out_lens.zero_()
            per_req[:nreq] = torch.tensor(np.diff(q[:nreq+1]), dtype=torch.int32)
            for token in range(ntok):
                req = int(np.searchsorted(q[:nreq+1], token, side="right") - 1)
                if token < q[nreq]:
                    out_lens[token] = lens[req] - (q[req+1]-q[req]) + token-q[req]+1
                    out_blocks[token] = blocks[req]
                    indices[token] = req
                else:
                    indices[token] = nreq+token-q[nreq]
                    out_blocks[token].zero_()
                decode[token] = 1
        return call


def make_batch(device="cpu", counts=(3, 1, 0, 5), placeholder=(2, 2, 0, 5)):
    from vllm.v1.worker.gpu.input_batch import InputBatch
    n = len(counts); nt = sum(counts)
    q = np.r_[0, np.cumsum(counts)].astype(np.int32)
    cpuq = np.r_[0, np.cumsum(placeholder)].astype(np.int32)
    a = np.arange(n, dtype=np.int32)
    values = {f.name: None for f in fields(InputBatch)}
    values.update(
        req_ids=[str(i) for i in range(n)], num_reqs=n, num_reqs_after_padding=n,
        idx_mapping=torch.arange(n, device=device), idx_mapping_np=a,
        expanded_idx_mapping=torch.arange(nt, device=device), expanded_local_pos=torch.arange(nt, device=device),
        num_scheduled_tokens=np.array(placeholder, dtype=np.int32),
        num_tokens=nt, num_tokens_after_padding=nt, num_draft_tokens=5,
        num_draft_tokens_per_req=np.array([2,0,0,3], dtype=np.int32),
        query_start_loc=torch.tensor(q, device=device), query_start_loc_np=cpuq,
        seq_lens=torch.tensor([40,44,0,80], dtype=torch.int32, device=device),
        seq_lens_cpu_upper_bound=torch.tensor([40,44,0,80], dtype=torch.int32),
        dcp_local_seq_lens=None, num_computed_tokens_np=a,
        prefill_len_np=np.zeros(n, dtype=np.int32), num_computed_prefill_tokens_np=a,
        is_prefilling_np=np.zeros(n, dtype=np.bool_), has_prefill=False,
        decode_graph_eligible=True, prefill_runs_as_decode_np=None,
        input_ids=torch.arange(nt, device=device), positions=torch.arange(nt, device=device),
        is_padding=torch.zeros(nt, dtype=torch.bool, device=device),
        logits_indices=torch.arange(nt, device=device), cu_num_logits=torch.tensor(q, device=device),
        cu_num_logits_np=q, prompt_lens=None,
    )
    return InputBatch(**values)


def main():
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.attention.ops import metadata as metadata_ops
    from vllm.v1.attention.backend import CommonAttentionMetadata, AttentionCGSupport
    from vllm.v1.kv_cache_interface import MLAAttentionSpec
    from vllm.v1.worker.gpu import ubatch_utils as ub
    from vllm.config import CUDAGraphMode
    results = []
    assert not torch.cuda.is_initialized()
    original_capability = indexer.current_platform
    fake_platform = NS(is_cuda=lambda: True, is_rocm=lambda: False,
                       is_device_capability_family=lambda x: x == 120,
                       is_device_capability=lambda x: x == (12,0))
    with patch.object(indexer, "current_platform", fake_platform), \
         patch.object(indexer, "has_deep_gemm", lambda: True), \
         patch.object(indexer, "num_compute_units", lambda _: 4):
        overlay.install(enable_dbo=True)
        results.append("fingerprints+install")
        cls = indexer.DeepseekV4IndexerBackend.get_builder_cls()
        cfg=config()
        assert cls.get_cudagraph_support(cfg,None) == AttentionCGSupport.ALWAYS
        assert indexer.DeepseekV4IndexerBackend.supports_device_cpu_query_lens_mismatch()
        assert indexer.DeepseekV41IndexerBackend.get_builder_cls() is indexer.DeepseekV32IndexerMetadataBuilder
        results.append("backend-specific-gate")
        spec=MLAAttentionSpec(block_size=256,num_kv_heads=1,head_size=128,
                              dtype=torch.uint8,tokens_per_state=4,alignment=512,model_version="deepseek_v4")
        with patch.object(indexer, "dsa_indexer_uses_fp4", lambda _: False):
            builder=cls(kv_cache_spec=spec,layer_names=["model.layers.2.attn.indexer.k_cache"],vllm_config=cfg,device=torch.device("cpu"),block_table_width=2)
        assert builder.supports_varlen and not builder.use_flattening
        assert builder._task3_decode_threshold(9)==16 and builder._task3_decode_threshold(10)==4
        results.append("varlen+bounded-eager-threshold")
        common=CommonAttentionMetadata(
            query_start_loc=torch.tensor([0,3,4,4,9],dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0,2,4,4,9],dtype=torch.int32),
            seq_lens=torch.tensor([40,44,0,80],dtype=torch.int32),num_reqs=4,
            num_actual_tokens=9,max_query_len=5,max_seq_len=80,
            block_table_tensor=torch.tensor([[1,2],[3,4],[5,6],[7,8]],dtype=torch.int32),
            slot_mapping=torch.zeros(9,dtype=torch.int64),
            seq_lens_cpu_upper_bound=torch.tensor([40,44,0,80],dtype=torch.int32),
            is_prefilling=torch.tensor([False,False,False,True]),
        )
        with patch.object(metadata_ops,"_indexer_decode_metadata_kernel",Kernel()), \
             patch.object(indexer,"get_compressed_slot_mapping",lambda n,*a,out,**kw:out[:n]), \
             patch.object(indexer,"get_paged_mqa_logits_metadata",lambda *a,**kw:torch.zeros((5,2),dtype=torch.int32)):
            result=builder.build(0,common)
        assert result.num_decodes==4 and result.num_prefills==0
        assert result.decode.seq_lens.flatten().tolist()==[9,9,10,11,19,19,19,19,20]
        assert result.decode.indices.tolist()==[0,0,0,1,3,3,3,3,3]
        assert result.decode.write_max_decode_len==16 and not result.decode.decode_is_uniform
        results.append("real-builder-device-ragged-contract")

        # A CPU placeholder [2,2,0,5] assigns token 2 to request1, but the
        # GPU [3,1,0,5] assigns it to request0. All-request coverage retains it.
        batch=make_batch(); tok=overlay._full_request_cover.set(True)
        try:
            slices=ub.create_ubatch_slices(batch,2)
            assert all(s.request_slice==slice(0,4) for s in slices)
            all_positions=[]
            for s in slices:
                sub=ub._slice_input_batch(batch,s,torch.zeros(5,dtype=torch.int32),torch.zeros(4,dtype=torch.int32))
                a,b=s.token_slice.start,s.token_slice.stop
                expected=np.clip(np.array([0,3,4,4,9])-a,0,b-a)
                assert sub.query_start_loc.tolist()==expected.tolist()
                ends=[3,4,4,9];starts=[0,3,4,4];seqs=[40,44,0,80]
                expected_seq=[max(0,z-max(0,e-b)) if min(e,b)>max(st,a) else 0 for st,e,z in zip(starts,ends,seqs)]
                assert sub.seq_lens.tolist()==expected_seq
                assert (sub.seq_lens_cpu_upper_bound>=sub.seq_lens).all()
                all_positions+=sub.input_ids.tolist()
            assert all_positions==list(range(9))
        finally:overlay._full_request_cover.reset(tok)
        results.append("dbo-full-uneven-ownership+zero-query+coverage")
        # Repeat with a long, highly skewed draft allocation crossing CPU cut.
        for counts in [(6,1,1,1),(1,1,1,6),(1,6,1,1),(1,1,6,1)]:
            batch=make_batch(counts=counts,placeholder=(3,2,2,2))
            out=torch.empty(4,dtype=torch.int32)
            overlay._device_window_lengths(batch,0,4,out)
            q=batch.query_start_loc.tolist();seq=batch.seq_lens.tolist()
            expect=[(z-max(0,e-4)) if min(e,4)>max(s,0) else 0 for s,e,z in zip(q[:-1],q[1:],seq)]
            assert out.tolist()==expect
        results.append("dbo-skewed-allocation-matrix")
        # Exercise the real UBatchRunner.prepare wrapper without constructing
        # CUDA streams or launching model threads. Capture the forward views.
        batch=make_batch()
        runner=object.__new__(ub.UBatchRunner)
        runner.vllm_config=config(dbo=True)
        runner.num_ubatches=2; runner.dcp_size=1; runner.dcp_rank=0;runner.cp_interleave=1
        runner.ubatch_query_start_loc=[torch.zeros(5,dtype=torch.int32) for _ in range(2)]
        runner.ubatch_seq_lens=[torch.zeros(4,dtype=torch.int32) for _ in range(2)]
        runner.ubatch_dcp_local_seq_lens=[None,None]
        seen=[]
        runner.model_state=NS(prepare_attn=lambda sub,*a,**kw:(seen.append(sub) or {}))
        runner.attn_groups=[];runner.kv_cache_config=None
        runner._make_forward_contexts=lambda *a:[]
        tables=(torch.arange(8,dtype=torch.int32).reshape(4,2),)
        mappings=torch.zeros(1,9,dtype=torch.int64)
        with patch.object(ub,"build_slot_mappings_by_layer",lambda *a:{}):
            runner.prepare(batch,tables,mappings,CUDAGraphMode.NONE)
        assert seen and all(sub.query_start_loc_np.tolist()==sub.query_start_loc.tolist() for sub in seen)
        assert batch.query_start_loc_np.tolist()==[0,2,4,4,9]
        results.append("dbo-eager-exact-local-view-preserves-full-sampler")
        seen.clear()
        with patch.object(ub,"build_slot_mappings_by_layer",lambda *a:{}), \
             patch.object(torch.Tensor,"cpu",side_effect=AssertionError("FULL must not copy to host")):
            state=runner.prepare(batch,tables,mappings,CUDAGraphMode.FULL,True)
        assert all(s.request_slice==slice(0,4) for s in state.slices)
        assert all(sub.num_reqs_after_padding==4 for sub in seen)
        assert not overlay._full_request_cover.get()
        results.append("dbo-full-prepare-no-host-copy+context-reset")
        # Wrong code changes must fail before the replacement is installed.
        try: overlay.rewrite_indexer_build("def build(self):\n    return 1\n")
        except RuntimeError: pass
        else: raise AssertionError("missing anchors were accepted")
        results.append("fail-closed-source-transform")
    assert not torch.cuda.is_initialized()
    print(json.dumps({"status":"pass","cpu_tests":results,"cuda_initialized":False},ensure_ascii=False))


if __name__=="__main__": main()

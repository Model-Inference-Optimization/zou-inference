"""CPU execution of actual nightly slicing and our staging; no CUDA init."""
from __future__ import annotations
import ast
import __future__
import copy
from dataclasses import dataclass,replace
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from typing import Any
import unittest

import aligned_inputs as aligned
import sm120_dbo_varlen as profile

ROOT=Path(__file__).resolve().parents[2]/"venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm"


def config():
    return NS(model_config=NS(hf_config=NS(architectures=["DeepseekV4ForCausalLM"],index_head_dim=128,index_n_heads=64,index_topk=512)),
              parallel_config=NS(tensor_parallel_size=1,data_parallel_size=4,pipeline_parallel_size=1,
                                 enable_expert_parallel=True,enable_dbo=True,num_ubatches=2,
                                 all2all_backend="allgather_reducescatter",enable_eplb=False,
                                 decode_context_parallel_size=1,prefill_context_parallel_size=1),
              speculative_config=NS(method="dspark",num_speculative_tokens=3,enable_adaptive_verification=False),
              attention_config=NS(indexer_kv_dtype="fp8"),kernel_config=NS(moe_backend="b12x"),
              compilation_config=NS(cudagraph_mode=NS(name="FULL_DECODE_ONLY"),max_cudagraph_capture_size=16),
              scheduler_config=NS(max_num_batched_tokens=17,max_num_scheduled_tokens=21),lora_config=None)


def native_functions(torch,np):
    ns=dict(torch=torch,np=np,dataclass=dataclass,replace=replace,Any=Any)
    selections={
        "v1/worker/ubatch_utils.py":{"UBatchSlice","_pad_out_ubatch_slices","maybe_create_ubatch_slices"},
        "v1/worker/gpu/input_batch.py":{"InputBatch"},
        aligned.SOURCE:{"create_ubatch_slices","_slice_input_batch","_slice_query_start_loc","_slice_seq_lens","slice_model_inputs","merge_ubatch_outputs"},
    }
    for relative,names in selections.items():
        tree=ast.parse((ROOT/relative).read_text())
        nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        assert {n.name for n in nodes}==names
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(ROOT/relative),"exec",flags=__future__.annotations.compiler_flag),ns)
    ns["IntermediateTensors"]=type("IntermediateTensors",(),{})
    return ns


def make_batch(ns,qlens,padded=None):
    t,np=ns["torch"],ns["np"]
    q=np.array([0,*np.cumsum(qlens)],dtype=np.int32)
    n=len(qlens);total=int(q[-1]);padded=total if padded is None else padded
    idx=np.arange(n,dtype=np.int64)+11
    seq=t.tensor(np.array(qlens)+100,dtype=t.int32)
    return ns["InputBatch"](
        req_ids=[f"req{i}" for i in range(n)],num_reqs=n,num_reqs_after_padding=n,
        idx_mapping=t.from_numpy(idx),idx_mapping_np=idx,expanded_idx_mapping=t.from_numpy(idx),
        expanded_local_pos=t.zeros(total,dtype=t.int32),num_scheduled_tokens=np.array(qlens,dtype=np.int32),
        num_tokens=total,num_tokens_after_padding=padded,num_draft_tokens=sum(max(0,x-1) for x in qlens),
        num_draft_tokens_per_req=np.maximum(np.array(qlens)-1,0),query_start_loc=t.from_numpy(q.copy()),query_start_loc_np=q,
        seq_lens=seq,seq_lens_cpu_upper_bound=seq.clone(),dcp_local_seq_lens=None,
        num_computed_tokens_np=np.full(n,100),prefill_len_np=np.full(n,100),num_computed_prefill_tokens_np=np.full(n,100),
        is_prefilling_np=np.array([x>4 for x in qlens]),has_prefill=any(x>4 for x in qlens),decode_graph_eligible=all(x==4 for x in qlens),
        input_ids=t.arange(padded,dtype=t.int32),positions=t.arange(padded,dtype=t.int64)+100,
        is_padding=t.arange(padded)>=total,logits_indices=t.arange(n),cu_num_logits=t.arange(n+1),cu_num_logits_np=np.arange(n+1),
        has_structured_output_reqs=False,prompt_lens=None)


class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import only CPU torch after confirming the profile itself is inert.
        assert "torch" not in sys.modules and "vllm" not in sys.modules
        import torch,numpy
        cls.torch,cls.np=torch,numpy
        assert not torch.cuda.is_initialized()
        cls.ns=native_functions(torch,numpy)
        aligned._TORCH=torch

    def test_configuration_scope(self):
        c=config();self.assertTrue(profile.eligible_config(c))
        for section,name,value in [
            ("parallel_config","enable_dbo",False),("parallel_config","num_ubatches",4),
            ("parallel_config","tensor_parallel_size",2),("parallel_config","enable_expert_parallel",False),
            ("parallel_config","data_parallel_size",2),("parallel_config","enable_eplb",True),
            ("speculative_config","num_speculative_tokens",4),("speculative_config","enable_adaptive_verification",True),
            ("attention_config","indexer_kv_dtype","mxfp4")]:
            other=copy.deepcopy(c);setattr(getattr(other,section),name,value)
            self.assertFalse(profile.eligible_config(other),(section,name,value))
        c.compilation_config.cudagraph_mode.name="PIECEWISE"
        self.assertFalse(profile.eligible_config(c))
        self.assertEqual(aligned.capacity_for(config()),24)

    def test_pinned_actual_source_and_ast(self):
        core=profile.load_core()
        self.assertEqual(len(core.verify_sources(ROOT,profile.EXPECTED_SOURCES)),24)
        profile.source_boundary_evidence(ROOT,config())
        source=(ROOT/aligned.SOURCE).read_text()
        self.assertEqual(sha256(source.encode()).hexdigest(),aligned.SOURCE_SHA256)
        tree=aligned.transformed_methods(source)
        compile(tree,"<actual-nightly-aligned-dbo>","exec",flags=__future__.annotations.compiler_flag)
        text=ast.unparse(tree)
        self.assertIn("uniform_token_count",text)
        self.assertIn("ubatch_idx=i",text)
        self.assertIn("token_offsets=",text)
        self.assertIn("merge_ubatch_outputs",text)
        self.assertNotIn("_task3_dbo",(ROOT/aligned.SOURCE).read_text())

    def test_native_k3_split_alignment_and_replay_refresh(self):
        ns,t=self.ns,self.torch
        batch=make_batch(ns,[4,4,4])
        slices=ns["create_ubatch_slices"](batch,2,uniform_token_count=4)
        self.assertEqual([(s.token_slice.start,s.token_slice.stop) for s in slices],[(0,4),(4,12)])
        runner=NS(num_ubatches=2,model_state=NS(rope_state=None),vllm_config=config(),device=t.device("cpu"),
                  kv_cache_config=NS(kv_cache_groups=[0,1,2]))
        aligned.allocate_lane_buffers(runner)
        runner._task3_dbo_original_slice=ns["slice_model_inputs"]
        self.assertEqual(runner._task3_dbo_alignment_bytes,2*24*4*8)
        slots=t.arange(36,dtype=t.int64).reshape(3,12)
        pointers=None
        for replay in range(3):
            batch.positions.add_(7)
            slots.add_(13)
            aligned.begin_prepare(runner,batch)
            staged=[]
            for lane,s in enumerate(slices):
                sub=ns["_slice_input_batch"](batch,s,t.empty(8,dtype=t.int32),t.empty(8,dtype=t.int32))
                if lane==1:self.assertEqual(sub.positions.data_ptr()%64,32)
                original=sub.positions.clone()
                staged_sub=aligned.align_lane_batch(runner,lane,sub,s.token_slice)
                staged_slots=aligned.align_lane_slots(runner,lane,slots[:,s.token_slice])
                self.assertEqual(staged_sub.positions.data_ptr()%64,0)
                self.assertEqual(staged_slots.data_ptr()%64,0)
                self.assertEqual(staged_slots.stride(0)*staged_slots.element_size()%64,0)
                t.testing.assert_close(staged_sub.positions,original)
                t.testing.assert_close(staged_slots,slots[:,s.token_slice])
                self.assertIs(staged_sub.query_start_loc,sub.query_start_loc)
                self.assertIs(staged_sub.seq_lens,sub.seq_lens)
                inputs=dict(input_ids=batch.input_ids,positions=batch.positions)
                sliced=aligned.slice_aligned_model_inputs(runner,lane,inputs,s.token_slice)
                self.assertEqual(sliced["positions"].data_ptr(),staged_sub.positions.data_ptr())
                staged.append((staged_sub.positions.data_ptr(),staged_slots.data_ptr()))
            self.assertNotEqual(staged[0][0],staged[1][0])
            if pointers is not None:self.assertEqual(staged,pointers)
            pointers=staged

    def test_transformed_prepare_wires_actual_native_metadata(self):
        ns,t=dict(self.ns),self.torch
        ns.update(CUDAGraphMode=NS(FULL="FULL"),UBatchState=lambda **kw:NS(**kw),
                  build_slot_mappings_by_layer=lambda slots,kv:{i:row for i,row in enumerate(slots)},
                  _task3_dbo_begin_prepare=aligned.begin_prepare,
                  _task3_dbo_align_batch=aligned.align_lane_batch,
                  _task3_dbo_align_slots=aligned.align_lane_slots,
                  _task3_dbo_slice_model_inputs=aligned.slice_aligned_model_inputs)
        tree=aligned.transformed_methods((ROOT/aligned.SOURCE).read_text())
        exec(compile(tree,"<real-transformed-prepare>","exec",flags=__future__.annotations.compiler_flag),ns)
        calls=[]
        def metadata(batch,mode,blocks,slots,groups,kv,**kwargs):
            calls.append((batch,blocks,slots,kwargs))
            return {"lane":kwargs["ubatch_idx"],"position_ptr":batch.positions.data_ptr()}
        runner=NS(num_ubatches=2,dcp_size=1,dcp_rank=0,cp_interleave=1,
                  vllm_config=config(),device=t.device("cpu"),attn_groups=[],
                  kv_cache_config=NS(kv_cache_groups=[0]),model_state=NS(rope_state=None,prepare_attn=metadata),
                  ubatch_query_start_loc=[t.empty(8,dtype=t.int32) for _ in range(2)],
                  ubatch_seq_lens=[t.empty(8,dtype=t.int32) for _ in range(2)],
                  ubatch_dcp_local_seq_lens=[None,None],
                  _make_forward_contexts=lambda slices,metadata,slots,padding:metadata)
        aligned.allocate_lane_buffers(runner)
        batch=make_batch(self.ns,[4,4,4])
        blocks=(t.arange(12).reshape(3,4),)
        slots=t.arange(12,dtype=t.int64).reshape(1,12)
        state=ns["prepare"](runner,batch,blocks,slots,NS(cg_mode="FULL",uniform_token_count=4),for_capture=True)
        self.assertEqual(len(calls),2)
        self.assertEqual(state.forward_contexts[1]["lane"],1)
        self.assertEqual(calls[1][0].query_start_loc.tolist(),[0,4,8])
        self.assertEqual(calls[1][1][0].tolist(),[[4,5,6,7],[8,9,10,11]])
        self.assertEqual(calls[1][0].positions.data_ptr()%64,0)
        self.assertEqual(calls[1][2].data_ptr()%64,0)
        self.assertEqual(calls[1][2].tolist(),[[4,5,6,7,8,9,10,11]])
        self.assertTrue(calls[1][3]["for_capture"])
        self.assertEqual(self.ns["slice_model_inputs"].__code__.co_filename,str(ROOT/aligned.SOURCE))

    def test_native_cross_request_and_empty_tail_metadata(self):
        ns,t=self.ns,self.torch
        batch=make_batch(ns,[1,7,4])
        slices=ns["create_ubatch_slices"](batch,2)
        subs=[ns["_slice_input_batch"](batch,s,t.empty(8,dtype=t.int32),t.empty(8,dtype=t.int32)) for s in slices]
        self.assertEqual(subs[0].query_start_loc.tolist(),[0,1,6])
        self.assertEqual(subs[1].query_start_loc.tolist(),[0,2,6])
        self.assertEqual(subs[0].seq_lens.tolist(),[101,105])
        self.assertEqual(subs[1].seq_lens.tolist(),[107,104])
        self.assertEqual(subs[0].idx_mapping.tolist(),[11,12])
        self.assertEqual(subs[1].idx_mapping.tolist(),[12,13])
        block_table=t.arange(12).reshape(3,4)
        self.assertEqual(block_table[slices[1].request_slice].tolist(),[[4,5,6,7],[8,9,10,11]])
        # Decode flattening retains the correct absolute causal bounds despite
        # local row IDs: request 1 contributes [101..105] then [106..107].
        bounds=[]
        for sub in subs:
            q=sub.query_start_loc.tolist()
            bounds.append([list(range(end-(q[i+1]-q[i])+1,end+1)) for i,end in enumerate(sub.seq_lens.tolist())])
        self.assertEqual(bounds,[[[101],[101,102,103,104,105]],[[106,107],[101,102,103,104]]])
        batch=make_batch(ns,[4,4],padded=16)
        tail_slice=ns["create_ubatch_slices"](batch,2,4)[1]
        tail=ns["_slice_input_batch"](batch,tail_slice,t.empty(8,dtype=t.int32),t.empty(8,dtype=t.int32))
        self.assertEqual(tail.num_tokens,0)
        self.assertEqual(tail.query_start_loc.tolist(),[0,0])
        self.assertEqual(tail.num_reqs,1)

    def test_native_dspark_recursive_output_merge(self):
        t=self.torch
        outputs=[(t.full((n,3),lane),[t.full((n,12),lane+7),t.full((n,12),lane+11)])
                 for lane,n in enumerate((4,8))]
        merged=self.ns["merge_ubatch_outputs"](outputs)
        self.assertEqual(merged[0].shape,(12,3))
        self.assertEqual(merged[1][0].shape,(12,12))
        t.testing.assert_close(merged[1][0],t.cat([outputs[0][1][0],outputs[1][1][0]]))

    def test_runtime_builder_isolation(self):
        t=self.torch
        names=("decode_lens_buffer","decode_seq_lens_buffer","decode_indices_buffer","per_req_decode_lens_buffer","expanded_block_table_buffer","scheduler_metadata_buffer")
        Builder=type("DeepseekV32IndexerMetadataBuilder",(),{})
        builders=[Builder(),Builder()]
        for b in builders:
            b.supports_varlen=True
            for name in names:setattr(b,name,t.zeros(16))
        runner=NS(num_ubatches=2,attn_groups=[[NS(metadata_builders=builders)]])
        self.assertEqual(aligned.validate_builder_isolation(runner),1)
        builders[1].decode_indices_buffer=builders[0].decode_indices_buffer
        with self.assertRaisesRegex(RuntimeError,"aliases"):
            aligned.validate_builder_isolation(runner)


if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contract))
    import torch
    print(json.dumps({"passed":result.wasSuccessful(),"tests":result.testsRun,"gpu_initialized":torch.cuda.is_initialized(),
                      "profile_sha256":sha256(Path(profile.__file__).read_bytes()).hexdigest(),
                      "alignment_sha256":sha256(Path(aligned.__file__).read_bytes()).hexdigest(),
                      "actual_native_source_executed":True,"gpu_complete_model_validated":False},indent=2))
    raise SystemExit(0 if result.wasSuccessful() and not torch.cuda.is_initialized() else 1)

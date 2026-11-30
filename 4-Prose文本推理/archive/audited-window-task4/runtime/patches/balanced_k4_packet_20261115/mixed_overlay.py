"""Extend reviewed packed FP8 ABI to genuine eager mixed/prefill steps.

No package/source edits, no extra persistent tensor pools, and no new collectives.
Pure decode capture and existing row envelopes stay on their reviewed path.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
import hashlib,json,os
from pathlib import Path
from mixed_packet_20261114.policy import mixed_counts
from .policy import use_decode_consumer
MAX_GLOBAL_ROWS=4*8576

HERE=Path(__file__).resolve().parent
_STATE=None
COUNTERS=Counter()
_OWNERS={}

def verify_sources():
    pins=json.loads((HERE/'source-pins.json').read_text())
    for name,expected in pins.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('Mixed packet upstream drift: '+name)
    return pins

def install(config):
    global _STATE
    if os.environ.get('TASK3_MIXED_PACKET')!='1':
        return {'installed':False}
    if _STATE is not None:
        return status()
    pins=verify_sources()
    import torch
    from b12x_ep_adapter_v2 import _vllm_b12x
    from b12x.moe import fused_moe
    from packed_fp8_transport_research.fused import worker_bootstrap as packet
    from packed_fp8_transport_research.fused import packet_impl,source_quant_packet
    from packed_fp8_transport_research.fused.packet_layout import validate_views
    p=config.parallel_config
    if (p.data_parallel_size,p.tensor_parallel_size,p.pipeline_parallel_size)!=(4,1,1) or not p.enable_expert_parallel:
        raise RuntimeError('Mixed packet qualifies only local TP1 DP4 EP4')
    if packet._STATE is None or packet._STATE.get('transport_mode')!='reviewed_async':
        raise RuntimeError('Install actual reviewed async packet before mixed extension')
    base=_vllm_b12x.B12xExperts
    if not getattr(base,'_task3_packet_fp8_fused',False):
        raise RuntimeError('Expected actual packet expert class')
    native_want=packet.want_packet
    decode_rows=frozenset(packet._STATE["global_rows"])

    def want(metadata,expert_map,dispatch_gate,rows):
        if native_want(metadata,expert_map,dispatch_gate,rows):
            return True
        sizes=None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
        if not mixed_counts(sizes) or torch.cuda.is_current_stream_capturing():
            return False
        total=sum(int(n) for n in sizes)
        enabled=bool(dispatch_gate(expert_map,total))
        # Unknown live row counts already require a native plan in workspace
        # selection. Resolve it here through the SAME loaded Experts instance
        # so prepare can choose its actual dtype before dispatch. This does not
        # assume every larger shape has the same backend.
        if not enabled and expert_map is not None:
            owner=_OWNERS.get(int(expert_map.data_ptr()))
            if owner is not None:
                plan=owner._plan(tokens=total,topk=6,activation=owner._task3_mixed_activation,
                                 apply_router_weight_on_input=False)
                enabled=plan.launch_plan.implementation=='dynamic'
                COUNTERS['prepare_plan_resolutions']+=1
        COUNTERS['mixed_packet_selected' if enabled else 'unknown_or_nondynamic_fallback']+=1
        if enabled: COUNTERS['global_rows_selected']+=total
        return enabled

    class MixedPacketExperts(base):
        _task3_mixed_packet=True
        def process_weights_after_loading(self,layer):
            super().process_weights_after_loading(layer)
            prepared=self._prepared()
            if (prepared.hidden_size,prepared.intermediate_size,prepared.num_experts)!=(4096,2048,64):
                raise ValueError('Mixed packet requires official H4096/I2048/E64 geometry')
            self._task3_mixed_activation=layer.activation
            _OWNERS[int(self._task3_map_ptr)]=self

        def apply(self,output,hidden_states,w1,w2,topk_weights,topk_ids,
                  activation,global_num_experts,expert_map,a1q_scale,a2_scale,
                  workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input):
            total=hidden_states.shape[0]
            if hidden_states.dtype!=torch.uint8 or hidden_states.is_contiguous() or use_decode_consumer(total,decode_rows):
                return super().apply(output,hidden_states,w1,w2,topk_weights,topk_ids,
                    activation,global_num_experts,expert_map,a1q_scale,a2_scale,
                    workspace13,workspace2,expert_tokens_meta,apply_router_weight_on_input)
            if (total>MAX_GLOBAL_ROWS or apply_router_weight_on_input or global_num_experts!=256
                    or expert_map is None or expert_map.data_ptr()!=self._task3_map_ptr):
                raise ValueError('Mixed packet geometry, expert ownership, or weighting changed')
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Large mixed packet is eager-only in this candidate')
            if output.dtype!=torch.bfloat16 or output.shape!=hidden_states.shape:
                raise ValueError('Mixed packet must preserve BF16 output geometry')
            validate_views(hidden_states,a1q_scale,topk_weights,topk_ids)
            plan=self._plan(tokens=total,topk=topk_ids.shape[1],activation=activation,
                            apply_router_weight_on_input=False)
            if plan.launch_plan.implementation!='dynamic':
                raise RuntimeError('Prepare and consumer disagree on dynamic plan')
            binding=fused_moe.bind(plan,
                scratch=_vllm_b12x._workspace_as_b12x_scratch(workspace2,plan),
                a=output,experts=self._prepared(),topk_weights=topk_weights,
                topk_ids=topk_ids,output=output,input_scales_static=True)
            if (binding.topk_weights.data_ptr()!=topk_weights.data_ptr()
                    or binding.topk_ids.data_ptr()!=topk_ids.data_ptr()):
                raise RuntimeError('Mixed packet binding copied route fields')
            COUNTERS['mixed_expert_calls']+=1
            return packet_impl.run_prequant(binding=replace(binding,a=hidden_states),
                task3_input_scales=a1q_scale,task3_expert_map=expert_map)

        @torch.inference_mode()
        def warmup_launches(self,layer,*,token_counts):
            count=super().warmup_launches(layer,token_counts=token_counts)
            prepared=self._prepared()
            if (prepared.hidden_size,prepared.intermediate_size,prepared.num_experts)!=(4096,2048,64):
                raise ValueError('Mixed packet requires loaded official H4096/I2048/E64 geometry')
            # All dynamic tile regimes are warmed with <=4096 rows; runtime M
            # and scratch extents are parameters, not cache-key constants.
            for n in (1024,2048,4096):
                plan=self._plan(tokens=n,topk=6,activation=layer.activation,
                                apply_router_weight_on_input=False)
                if plan.launch_plan.implementation!='dynamic':
                    raise RuntimeError('Mixed packet warmup expected dynamic plan')
                a=torch.zeros((n,4096),dtype=torch.bfloat16,device=prepared.w1_fp4.device)
                weights=torch.full((n,6),1/6,dtype=torch.float32,device=a.device)
                output=torch.empty_like(a)
                scratch=torch.empty((_vllm_b12x._b12x_scratch_nbytes(plan),),dtype=torch.uint8,device=a.device)
                for dtype in (torch.int32,torch.int64):
                    ids=(torch.arange(n*6,device=a.device).reshape(n,6)%256).to(dtype)
                    q,s,w,gids=__import__('packed_fp8_transport_research.fused.packet_layout',fromlist=['PacketLayout']).PacketLayout.make(4096,6,ids.element_size()).views(
                        source_quant_packet.quantize_packet(a,weights,ids))
                    binding=fused_moe.bind(plan,scratch=scratch,a=output,experts=prepared,
                        topk_weights=w,topk_ids=gids,output=output,input_scales_static=True)
                    packet_impl.run_prequant(binding=replace(binding,a=q),
                        task3_input_scales=s,task3_expert_map=layer.expert_map)
                    count+=1
            return count

    packet.want_packet=want
    _vllm_b12x.B12xExperts=MixedPacketExperts
    _STATE={'installed':True,'min_global_rows':513,'max_global_rows':MAX_GLOBAL_ROWS,
        'transport':'one quantized packet AllGatherV replacing separate values/scales/weights/ids',
        'pure_decode_capture':'explicit K4 row set through640','large_mixed_capture':False,
        'additional_persistent_tensors':0,'unknown_shapes':'resolve actual loaded owner plan before dispatch','source_pins':pins,'GPU_qualified':False}
    return status()

def status():
    return {'installation':_STATE,'counters':dict(COUNTERS)}

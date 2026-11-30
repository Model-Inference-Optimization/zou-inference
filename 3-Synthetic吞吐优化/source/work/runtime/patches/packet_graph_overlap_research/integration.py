"""Fuse packet transport with capture-local AgRs overlap in fresh DBO workers."""
from __future__ import annotations
from collections import Counter
import json,os,sys
from pathlib import Path
from agrs_graph_overlap_research.graph_overlap import GraphOverlap,GraphReceipt
_STATE=None
_COUNTERS=Counter()

class PacketGraphOverlap(GraphOverlap):
    def __init__(self,*args,packet,producer,layout,**kwargs):
        super().__init__(*args,**kwargs)
        self.packet=packet;self.producer=producer;self.layout=layout
        self.rows=packet.selected_rows()
        self.whole_decode=os.environ.get("TASK3_PACKET_GRAPH_WHOLE_DECODE")=="1"
        self.serial_graph_stream=None

    def active(self):
        b=self.overlay._B
        return b.torch.cuda.is_current_stream_capturing() and (b.ub.dbo_enabled() or self.whole_decode)

    def enqueue(self,operation,inputs):
        o=self.overlay;b=o._B
        if b.ub.dbo_enabled():return super().enqueue(operation,inputs)
        if not self.active() or self.serial_graph_stream is None:
            raise RuntimeError('Whole-decode graph stream must be initialized before capture')
        caller=b.current_stream()
        ready,done=b.torch.cuda.Event(),b.torch.cuda.Event()
        ready.record(caller)
        with b.torch.cuda.stream(self.serial_graph_stream):
            self.serial_graph_stream.wait_event(ready)
            o._record_tree(inputs,self.serial_graph_stream)
            result=operation()
            done.record(self.serial_graph_stream)
        _COUNTERS['whole_decode_graph_comm']+=1
        return GraphReceipt(o,result,caller,ready,done,inputs)

    def prepare(self,instance,a1,topk_weights,topk_ids,num_experts,expert_map,
                apply_router_weight_on_input,quant_config,defer_input_quant=False):
        args=(instance,a1,topk_weights,topk_ids,num_experts,expert_map,
              apply_router_weight_on_input,quant_config,defer_input_quant)
        if not self.active():
            return self.previous_prepare(*args)
        if (not defer_input_quant or not self.packet.want_packet(
                self.get_forward_context().dp_metadata,expert_map,
                self.dispatch_gate,self.rows)):
            _COUNTERS['capture_native_or_separate_fp8']+=1
            return super().prepare(*args)
        if apply_router_weight_on_input or instance._lora_context is not None:
            raise ValueError('Packet graph excludes input router weighting and LoRA')
        if num_experts!=256 or expert_map is None or expert_map.numel()!=256:
            raise ValueError('Packet graph requires the loaded E256 partition')
        group=self.overlay._ensure_agrs(instance)
        packed=self.producer.quantize_packet(a1,topk_weights,topk_ids)
        layout=self.layout.make(a1.shape[1],topk_weights.shape[1],topk_ids.element_size())
        receipt=self.enqueue(
            lambda:self.packet.packet_fields(group,packed,a1.shape[0],
                instance.is_sequence_parallel,layout),
            (a1,topk_weights,topk_ids,packed))
        _COUNTERS['capture_packet_collectives']+=1
        def receive():return self.packet.result_tuple(receipt.receive())
        return self.overlay._callbacks(receipt,receive)

def install(config):
    global _STATE
    if os.environ.get('TASK3_PACKET_GRAPH_OVERLAP')!='1':
        return {'installed':False}
    if _STATE is not None:raise RuntimeError('Install once in a fresh worker')
    p=config.parallel_config
    if not (p.enable_dbo and p.enable_expert_parallel and p.data_parallel_size==4
            and p.tensor_parallel_size==1 and p.pipeline_parallel_size==1):
        raise ValueError('Packet graph expects TP1 DP4 EP4 with DBO')
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
    from vllm.forward_context import get_forward_context
    from packed_fp8_transport_research.fused import worker_bootstrap as packet
    from packed_fp8_transport_research.fused import source_quant_packet as producer
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout
    from source_quant import quantize
    cls=naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular
    overlay=sys.modules.get('task3_agrs_async_nightly')
    entry=sys.modules.get('task3_agrs_fp8_entry')
    if (overlay is None or not overlay._INSTALLED or entry is None or not entry._INSTALLED
            or packet._STATE is None or cls.finalize_async is not overlay._finalize_async
            or cls.prepare.__module__!=packet.__name__
            or cls.prepare_async.__module__!=packet.__name__):
        raise RuntimeError('Install reviewed nightly + FP8 bridge + packet before graph composition')
    adapter=PacketGraphOverlap(overlay,cls.prepare_async,cls.finalize_async,
        quantize=quantize,dispatch_gate=entry.dispatch_uses_fp8,
        get_forward_context=get_forward_context,packet=packet,producer=producer,layout=PacketLayout)
    def prepare_async(instance,*args,**kwargs):return adapter.prepare(instance,*args,**kwargs)
    def finalize_async(instance,*args,**kwargs):return adapter.finalize(instance,*args,**kwargs)
    prepare_async._task3_packet_graph_overlap=True
    finalize_async._task3_packet_graph_overlap=True
    cls.prepare_async,cls.finalize_async=prepare_async,finalize_async
    _STATE=adapter
    return status()

def status():
    return {'installed':_STATE is not None,'capture_python_calls_not_replays':dict(_COUNTERS),
        'path':'fused source packet -> one asynchronous AG -> strided packet MoE -> asynchronous BF16 RS',
        'event_and_buffer_lifetime':'existing capture-local graph receipts and per-lane combine storage',
        'whole_decode_graph_overlap':bool(_STATE and _STATE.whole_decode),
        'gpu_qualified':False,'full_model_improvement':None}

class Task3PacketGraphWorkerExtension:
    def init_worker_extension(self):
        from packed_fp8_transport_research.fused import worker_bootstrap as packet
        packet_state=packet.install(self.vllm_config)
        result=install(self.vllm_config)
        if _STATE.whole_decode:
            import torch
            # Worker initialization runs after device selection, before model capture.
            _STATE.serial_graph_stream=torch.cuda.Stream(device=torch.cuda.current_device())
        print('[task3-packet-graph] '+json.dumps({'packet':packet_state,'graph':result}),file=sys.stderr,flush=True)
    def task3_packet_graph_status(self):return status()

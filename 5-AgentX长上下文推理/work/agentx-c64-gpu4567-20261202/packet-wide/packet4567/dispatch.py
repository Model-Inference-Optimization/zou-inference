"""Fresh deterministic native EP plus qualified byte-packet/source-FP8 frontends.

Only prepare and expert dispatch change. NativeDBO BF16 finalization, receiver
waits, full-capacity lane combine storage and native BF16 fallback are retained.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path

_STATE = None
_GATES = {}
_OWNERS = {}
# Immutable global rows: the explicit candidate operator matrix, never history.
MIN_ROWS, MAX_ROWS = 1, 34304
WARMUP_ROWS = frozenset((128,192,256,384,512))
_PROVIDER = None
_EXPERT_CLASS = None
_EXPERT_PLAN = None
ADMISSION_FINGERPRINT = sha256(b"packetwide4567/rows1..34304/deterministic-grouped128/full-route/topk6/v1").hexdigest()
_COUNTERS = Counter()
_COMPILES = []
_SELECTIONS = {}
_FAILURES = []
PACKET_ROWS = frozenset((128, 192, 256, 384, 512))
FC1_SHA = "e15802e622bf8f6441c30d74dd140da552f8082acee8022625f7cc68f154184d"
OPERATOR_GATE_MANIFEST = "e2406f24346d0853e0cf2caf391fbbbb8cfcc471e6f275e22c9cdbe654b20955"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def receipt(path):
    """Consume the actual all-four-rank expanded eager+graph gate result."""
    from packetdbo.contracts import RESULTS
    path = Path(path).resolve()
    require(path.parent.parent == RESULTS and path.name == "summary.json", "Own packet operator receipt")
    value = json.loads(path.read_text())
    require(value.get("status") == "four_rank_two_private_lane_operator_gate_passed" and
        value.get("package_sha256") == OPERATOR_GATE_MANIFEST and
        value.get("physical_gpus") == [0,1,2,3], "Exact passed packet gate package/GPU identity")
    records = value.get("records_by_rank", [])
    require(len(records) == 4 and {r.get("rank") for r in records} == set(range(4)), "All four packet gate receipts")
    wanted = {((0,7,31,128), "torch.int32"), ((0,7,31,128), "torch.int64"),
              ((32,32,32,32), "torch.int32"), ((32,32,32,32), "torch.int64"),
              ((48,48,48,48), "torch.int32"), ((48,48,48,48), "torch.int64")}
    for rank in records:
        require(rank.get("passed") is True, "Packet operator rank did not pass")
        cases = rank.get("cases", [])
        require({(tuple(c["counts"]), c["id_dtype"]) for c in cases} == wanted and len(cases) == 6,
            "Original expanded count/dtype matrix required")
        for case in cases:
            require(len(case.get("checks", [])) == 6, "Three eager plus three live operator graph A/B/A checks")
            for pair in case["checks"]:
                require(len(pair) == 2, "Both independent lanes qualified")
                for lane in pair:
                    require(set(lane) == {"native", "packet", "fp8", "bf16"}, "All original consumer paths")
                    for stages in lane.values():
                        require(set(stages) == {"route", "partial", "bf16_rs"}, "Full route/partial/BF16 RS checks")
                        for metric in stages.values():
                            require(metric["finite"] and metric["relative_l2"] <= .03 and metric["cosine"] >= .999,
                                "Original numerical threshold violated")
        witnesses = rank.get("compile_witness", [])
        require({r["path"] for r in witnesses} == {"packet", "fp8", "bf16"} and
            all(r["deterministic_output"] and r["register_epilogue"] for r in witnesses),
            "Actual deterministic FC1 compilation witnesses")
    return dict(path=str(path), sha256=sha256(path.read_bytes()).hexdigest(),
        operator_package_sha256=OPERATOR_GATE_MANIFEST, all4_passed=True, full_model_qualified=False)


def _rows(metadata):
    sizes = None if metadata is None else metadata.get_chunk_sizes_across_dp_rank()
    return None if sizes is None else sum(int(n) for n in sizes)


def _want(expert_map, rows):
    if expert_map is None or rows is None or not MIN_ROWS <= int(rows) <= MAX_ROWS:
        return False
    owner = _OWNERS.get(int(expert_map.data_ptr()))
    require(owner is not None and owner["map"].data_ptr() == expert_map.data_ptr(),
        "Exact loaded expert owner must precede first source-FP8 collective")
    require(owner["ready"] and owner["owners"] and _PROVIDER is not None and _EXPERT_CLASS is not None,
        "Source-proven owner plan invariant before graph/eager execution")
    require(all(type(x) is _EXPERT_CLASS and type(x)._plan is _EXPERT_PLAN and
        _EXPERT_CLASS.__bases__[0]._plan is _PROVIDER and
        x._task3_global_e == 256 and x._task3_local_e == 64 and
        x._quant_mode == "w4a8_mx" for x in owner["owners"]),
        "Loaded deterministic provider/geometry/quant mode drift")
    return True


def _packet_fields(overlay, owner, packet, rows, layout):
    group = overlay._ensure_agrs(owner)
    manager = group.device_communicator.all2all_manager
    comm = manager._get_comm_group(owner.is_sequence_parallel)
    sizes = manager._get_sizes(rows, comm)
    return layout.views(comm.all_gatherv(packet, dim=0, sizes=sizes))


def _result(fields):
    q, scales, weights, ids = fields
    return q, scales, None, ids, weights


def make_prepare(original, overlay, producer, quantize, layout_cls, get_forward_context):
    def prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant=False):
        rows = _rows(get_forward_context().dp_metadata)
        wanted = defer_input_quant and _want(expert_map, rows)
        key = str(None if expert_map is None else int(expert_map.data_ptr())) + ":" + str(rows) + ":" + str(bool(defer_input_quant))
        path = "packet" if wanted and rows in PACKET_ROWS else "fp8" if wanted else "native_bf16"
        previous = _SELECTIONS.setdefault(key, dict(path=path, calls=0))
        require(previous["path"] == path, "Transport selection changed for identical gathered rows")
        previous["calls"] += 1
        if not wanted:
            return original(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant)
        require(a1.ndim == 2 and a1.shape[1] == 4096 and tuple(topk_ids.shape) == (a1.shape[0],6) and
            topk_weights.shape == topk_ids.shape, "Official H4096/local-M/topk6 dispatch geometry")
        require(not apply_router_weight_on_input and self._lora_context is None and
            num_experts == 256 and expert_map.numel() == 256, "Official E256 output-weighted noLoRA dispatch")
        group = overlay._ensure_agrs(self)
        if rows in PACKET_ROWS:
            packet = producer.quantize_packet(a1, topk_weights, topk_ids)
            layout = layout_cls.make(4096, 6, topk_ids.element_size())
            with self._comm_region():
                fields = _packet_fields(overlay, self, packet, a1.shape[0], layout)
            _COUNTERS["sync_packet_calls_not_replays"] += 1
            return _result(fields)
        q, scales = quantize(a1)
        with self._comm_region():
            result = group.dispatch(q, topk_weights, topk_ids,
                is_sequence_parallel=self.is_sequence_parallel, extra_tensors=[scales])
        q, weights, ids, extras = result
        require(len(extras) == 1, "Exactly one source MXFP8 scale field")
        _COUNTERS["sync_fp8_calls_not_replays"] += 1
        return q, extras[0], None, ids, weights
    return prepare


def make_prepare_async(original, sync_prepare, overlay, producer, quantize, layout_cls, get_forward_context):
    def prepare_async(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                      apply_router_weight_on_input, quant_config, defer_input_quant=False):
        rows = _rows(get_forward_context().dp_metadata)
        wanted = defer_input_quant and _want(expert_map, rows)
        key = str(None if expert_map is None else int(expert_map.data_ptr())) + ":" + str(rows) + ":" + str(bool(defer_input_quant))
        path = "packet" if wanted and rows in PACKET_ROWS else "fp8" if wanted else "native_bf16"
        previous = _SELECTIONS.setdefault(key, dict(path=path, calls=0))
        require(previous["path"] == path, "Transport selection changed for identical gathered rows")
        previous["calls"] += 1
        if not wanted:
            return original(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                apply_router_weight_on_input, quant_config, defer_input_quant)
        require(a1.ndim == 2 and a1.shape[1] == 4096 and tuple(topk_ids.shape) == (a1.shape[0],6) and
            topk_weights.shape == topk_ids.shape, "Official H4096/local-M/topk6 dispatch geometry")
        require(not apply_router_weight_on_input and self._lora_context is None and
            num_experts == 256 and expert_map.numel() == 256, "Official E256 output-weighted noLoRA async dispatch")
        if overlay._B.torch.cuda.is_current_stream_capturing():
            result = sync_prepare(self, a1, topk_weights, topk_ids, num_experts, expert_map,
                False, quant_config, defer_input_quant)
            return None, lambda: result
        group = overlay._ensure_agrs(self)
        if rows in PACKET_ROWS:
            packet = producer.quantize_packet(a1, topk_weights, topk_ids)
            layout = layout_cls.make(4096, 6, topk_ids.element_size())
            pending = overlay._enqueue(lambda: _packet_fields(overlay, self, packet, a1.shape[0], layout),
                (a1, topk_weights, topk_ids, packet), a1.device)
            def receive():
                return _result(pending.receive())
            _COUNTERS["async_packet_calls_not_replays"] += 1
        else:
            q, scales = quantize(a1)
            pending = overlay._enqueue(lambda: group.dispatch(q, topk_weights, topk_ids,
                is_sequence_parallel=self.is_sequence_parallel, extra_tensors=[scales]),
                (a1, q, scales, topk_weights, topk_ids), a1.device)
            def receive():
                q, weights, ids, extras = pending.receive()
                require(len(extras) == 1, "Exactly one async MXFP8 scale field")
                return q, extras[0], None, ids, weights
            _COUNTERS["async_fp8_calls_not_replays"] += 1
        return overlay._callbacks(pending, receive)
    return prepare_async


def install(worker, overlay, operator_receipt):
    global _STATE, _PROVIDER, _EXPERT_CLASS, _EXPERT_PLAN
    require(_STATE is None, "One fresh packet service composition")
    from packetdbo.contracts import verify, PACKAGE, sha
    verify()
    from . import operator_receipt as gate_receipt
    gate = gate_receipt.validate(operator_receipt)
    runner = worker.model_runner
    require(getattr(runner, "model", None) is None and getattr(runner, "cudagraph_manager", None) is None,
        "Packet consumers before model/warmup/graphs")
    import torch
    from b12x.moe import fused_moe
    from vllm.forward_context import get_forward_context
    from vllm.model_executor.layers.fused_moe import b12x as vllm_b12x
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep as naive
    from fc1det import integration as fc1
    from fc1det.phase1_register import W4A8MaterializedPhase1Kernel as Candidate
    from epdiag import integration as ep
    from reentry_packet import packet_dynamic, packet_impl, source_quant_packet as producer
    from reentry_packet.packet_layout import PacketLayout, validate_views
    from reentry_fp8 import task3_fp8_dynamic, task3_fp8_impl
    from packetdbo.source_quant import quantize, warmup
    require(ep.status().get("active") and fc1.status().get("active"), "Original native deterministic EP and passed FC1 first")
    require(sha(Path(inspect.getsourcefile(Candidate))) == FC1_SHA, "Exact passed deterministic FC1 class")
    cls = naive.MoEPrepareAndFinalizeNaiveDPEPModular
    require(overlay._INSTALLED and cls.prepare_async is overlay._prepare_async and
        cls.finalize_async is overlay._finalize_async and
        cls._allocate_combine_input is overlay._allocate_combine_input,
        "Exact nativeDBO async/finalize/private combine storage before dispatch")
    Parent = vllm_b12x.B12xExperts
    require(getattr(Parent, "_epdiag", False), "Actual native deterministic EP class")
    require(Parent.__name__ == "DeterministicEPExperts" and Parent._plan.__qualname__ == "install.<locals>.DeterministicEPExperts._plan",
        "Exact explicit native grouped128 deterministic plan provider")
    provider_path = Path(inspect.getsourcefile(Parent._plan)).resolve()
    require(provider_path == Path("/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130/ep-native-deterministic-v2/epdiag/integration.py") and
        sha(provider_path) == "ad6df8bfe1565ca3298b4fdc93b75401256cfe2f4bc20c3a0d1c2ac55fbbd6cb",
        "Exact pinned all-positive-row deterministic/full-route plan constructor")
    require(ep._STATE["provider"] is Parent, "Actual native provider identity, not marker only")
    _PROVIDER = Parent._plan
    finalize, allocate, finalize_async = cls.finalize, cls._allocate_combine_input, cls.finalize_async
    for name, dynamic, impl in (("packet", packet_dynamic, packet_impl), ("fp8", task3_fp8_dynamic, task3_fp8_impl)):
        require(not impl._DYNAMIC_KERNEL_CACHE, "New consumer cache before compilation")
        dynamic.W4A8MaterializedPhase1Kernel = Candidate
        previous = impl.b12x_compile
        def compiled(func, *args, _name=name, _previous=previous, **kwargs):
            kernel = getattr(func, "_kernel", None)
            phase1 = getattr(kernel, "materialized_phase1_kernel", None)
            if kernel is not None:
                require(isinstance(phase1, Candidate) and phase1.deterministic_output and phase1.task3_register_epilogue,
                    "Actual source FP8/packet deterministic FC1 constructor")
                _COMPILES.append(dict(path=_name, deterministic=True, candidate_sha256=FC1_SHA))
            return _previous(func, *args, **kwargs)
        impl.b12x_compile = compiled

    def execute(plan, scratch, q, scales, weights, ids, prepared, output, expert_map):
        require(plan.launch_plan.deterministic_output and plan.launch_plan.implementation == "dynamic",
            "Every source FP8 plan must stay deterministic dynamic")
        packet = not q.is_contiguous()
        if packet:
            validate_views(q, scales, weights, ids)
        else:
            require(q.dtype == scales.dtype == torch.uint8 and q.is_contiguous() and scales.is_contiguous(),
                "Contiguous FP8 payload/scales or exact packet views")
        binding = fused_moe.bind(plan, scratch=scratch, a=output, experts=prepared,
            topk_weights=weights, topk_ids=ids, output=output, input_scales_static=True)
        require(binding.topk_weights.data_ptr() == weights.data_ptr() and binding.topk_ids.data_ptr() == ids.data_ptr(),
            "No route copies in packet/source FP8 binding")
        impl = packet_impl if packet else task3_fp8_impl
        return impl.run_prequant(binding=replace(binding, a=q),
            task3_input_scales=scales, task3_expert_map=expert_map)

    class PacketDBOExperts(Parent):
        _packetdbo = True
        _packetdbo_native_parent = Parent
        def process_weights_after_loading(self, layer):
            super().process_weights_after_loading(layer)
            mapping = layer.expert_map
            require(mapping is not None and mapping.data_ptr() == self._task3_map_ptr,
                "Exact loaded owner expert map before immutable admission")
            prepared = self._prepared()
            require((prepared.num_experts, prepared.hidden_size, prepared.intermediate_size) == (64,4096,2048),
                "Official E64/H4096/I2048 owner before fixed admission")
            require(type(self) is PacketDBOExperts and Parent._plan is _PROVIDER and
                self._task3_global_e == 256 and self._task3_local_e == 64 and self._quant_mode == "w4a8_mx",
                "Loaded owner is exact source-proven all-row deterministic provider")
            existing = _OWNERS.get(int(mapping.data_ptr()))
            if existing is None:
                _OWNERS[int(mapping.data_ptr())] = dict(map=mapping, owners=[self],
                    ready=True, fingerprint=ADMISSION_FINGERPRINT)
            else:
                require(existing["ready"] and self not in existing["owners"],
                    "Shared map must retain exact immutable owner admission")
                existing["owners"].append(self)

        def _plan(self, *, tokens, topk, activation, apply_router_weight_on_input=False):
            plan = super()._plan(tokens=tokens, topk=topk, activation=activation,
                apply_router_weight_on_input=apply_router_weight_on_input)
            require(plan.launch_plan.deterministic_output and plan.launch_plan.implementation == "dynamic",
                "No atomic/micro source FP8 fallback")
            if hasattr(self, "_task3_map_ptr"):
                _GATES.setdefault(int(self._task3_map_ptr), {})[int(tokens)] = "deterministic_grouped128"
            route_specs = [spec for spec in plan._core_workspace_plan.tensor_specs if spec.name == "route_output"]
            require(len(route_specs) == 1 and tuple(route_specs[0].shape) == (max(int(tokens),1)*6,4096),
                "Every cold/cached source plan preserves full Mtopk route workspace")
            return plan

        def apply(self, output, hidden_states, w1, w2, topk_weights, topk_ids,
                  activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                  workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input):
            if hidden_states.dtype != torch.uint8:
                _COUNTERS["native_bf16_expert_calls_not_replays"] += 1
                return super().apply(output, hidden_states, w1, w2, topk_weights, topk_ids,
                    activation, global_num_experts, expert_map, a1q_scale, a2_scale,
                    workspace13, workspace2, expert_tokens_meta, apply_router_weight_on_input)
            try:
                require(not apply_router_weight_on_input and a1q_scale is not None and
                    expert_map is not None and expert_map.data_ptr() == self._task3_map_ptr and
                    global_num_experts == 256, "Exact loaded source FP8 partition/weighting")
                require(output.dtype == torch.bfloat16 and output.shape == hidden_states.shape,
                    "Original BF16 output geometry")
                if not hidden_states.shape[0]:
                    return
                plan = self._plan(tokens=int(hidden_states.shape[0]), topk=int(topk_ids.shape[1]),
                    activation=activation, apply_router_weight_on_input=False)
                _COUNTERS["packet_expert_calls_not_replays" if not hidden_states.is_contiguous()
                    else "fp8_expert_calls_not_replays"] += 1
                return execute(plan, vllm_b12x._workspace_as_b12x_scratch(workspace2, plan), hidden_states,
                    a1q_scale, topk_weights, topk_ids, self._prepared(), output, expert_map)
            except BaseException as error:
                _FAILURES.append(type(error).__name__ + ": " + str(error))
                raise

        @torch.inference_mode()
        def warmup_launches(self, layer, *, token_counts):
            count = super().warmup_launches(layer, token_counts=token_counts)
            prepared = self._prepared()
            require((prepared.num_experts, prepared.hidden_size, prepared.intermediate_size) == (64,4096,2048),
                "Official local E64/H4096/I2048 target/draft")
            warmup()
            local = {int(n) for n in token_counts if int(n) > 0}
            counts = sorted(local | {4*n for n in local} | WARMUP_ROWS)
            mapping = layer.expert_map
            device = prepared.w1_fp4.device
            owned = torch.tensor([gid for gid, lid in enumerate(mapping.detach().cpu().tolist()) if lid >= 0],
                dtype=torch.int32, device=device)
            for n in counts:
                plan = self._plan(tokens=n, topk=6, activation=layer.activation, apply_router_weight_on_input=False)
                a = torch.zeros((n,4096), dtype=torch.bfloat16, device=device)
                out = torch.empty_like(a)
                weights = torch.full((n,6), 1/6, dtype=torch.float32, device=device)
                scratch = torch.empty((vllm_b12x._b12x_scratch_nbytes(plan),), dtype=torch.uint8, device=device)
                for dtype in (torch.int32, torch.int64):
                    ids = owned[torch.arange(6, device=device)].to(dtype).expand(n,-1).contiguous()
                    q, scales = quantize(a)
                    execute(plan, scratch, q, scales, weights, ids, prepared, out, mapping)
                    count += 1
                    if n in PACKET_ROWS:
                        packet = producer.quantize_packet(a, weights, ids)
                        fields = PacketLayout.make(4096,6,ids.element_size()).views(packet)
                        execute(plan, scratch, *fields[:2], fields[2], fields[3], prepared, out, mapping)
                        count += 1
            return count

    _EXPERT_CLASS = PacketDBOExperts
    _EXPERT_PLAN = PacketDBOExperts._plan
    original_prepare, original_async = cls.prepare, cls.prepare_async
    cls.prepare = make_prepare(original_prepare, overlay, producer, quantize, PacketLayout, get_forward_context)
    cls.prepare_async = make_prepare_async(original_async, cls.prepare, overlay, producer,
        quantize, PacketLayout, get_forward_context)
    vllm_b12x.B12xExperts = PacketDBOExperts
    require(cls.finalize is finalize and cls.finalize_async is finalize_async and cls._allocate_combine_input is allocate,
        "BF16 finalization/combine storage untouched")
    _STATE = dict(active=True, generation=os.environ["TASK4_LAUNCH_GENERATION"],
        rank=worker.vllm_config.parallel_config.data_parallel_rank, operator_gate=gate,
        packet_rows=sorted(PACKET_ROWS), admitted_row_range=[MIN_ROWS,MAX_ROWS],
        admission_fingerprint=ADMISSION_FINGERPRINT, admission_history_independent=True,
        source_fp8_fallback=True, native_bf16_fallback=True,
        original_expert_parent=Parent.__module__ + "." + Parent.__name__,
        native_BF16_finalize_retained=True, two_dbo=True, moe_stream_overlay=False,
        source_manifest=sha(PACKAGE/"manifest.json"), formal_eligible=False)
    return status()


def status():
    if _STATE is None:
        return dict(active=False)
    return dict(_STATE, counters=dict(_COUNTERS), compile_witness=list(_COMPILES),
        plan_maps=len(_GATES), owner_maps=len(_OWNERS), selections=dict(_SELECTIONS),
        admission_fingerprint=ADMISSION_FINGERPRINT, admitted_row_range=[MIN_ROWS,MAX_ROWS],
        owners_ready=all(v["ready"] for v in _OWNERS.values()),
        failures=list(_FAILURES),
        graph_counts="Python calls do not count CUDA graph replays")

"""Reuse eager B12X EP gather inputs over the full MoERunner consumer scope.

No output/result tensor is pooled. Captured graphs, unsupported communicators,
non-B12X models and capacity misses use the original allocation path.
"""
from __future__ import annotations
from contextvars import ContextVar
from dataclasses import dataclass, field
import inspect
import os
import torch
from .pool import ScratchPool

_scope = ContextVar('task3_moe_gather_scratch_scope', default=None)
_pool = None
_installed = False
_stats = dict(scopes=0, capture_fallback=0, unsupported_fallback=0,
              pooled_tensors=0, capacity_fallback=0)

@dataclass
class _Scope:
    owner: tuple
    leases: list = field(default_factory=list)
    call_index: int = 0


def _owner():
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id
    from vllm.v1.worker import workspace
    return (int(dbo_current_ubatch_id()), int(workspace._workspace_lane.get()))


def _eligible_runner(runner):
    cfg = runner.moe_config
    kernel = getattr(runner._quant_method, 'moe_kernel', None)
    experts = getattr(kernel, 'fused_experts', None)
    return (cfg.dp_size == 4 and cfg.tp_size == 1 and cfg.moe_parallel_config.use_ep
            and bool(getattr(experts, '_task3_ep_research_v2', False)))


def _storage_ptr(tensor):
    return tensor.untyped_storage().data_ptr()


def _leaks_scratch(result, leases):
    if not leases:
        return False
    pointers = {_storage_ptr(lease.tensor) for lease in leases}
    if isinstance(result, torch.Tensor):
        return _storage_ptr(result) in pointers
    if isinstance(result, (tuple, list)):
        return any(_leaks_scratch(item, leases) for item in result)
    if result is None:
        return False
    # Deferred results may retain gather buffers, so they are not qualified.
    return True


def install(*, max_rows=32768, max_cached_bytes=1024**3):
    global _pool, _installed
    if _installed:
        return status()
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.distributed.device_communicators.all_reduce_utils import should_nccl_symm_mem_ag_rs
    original_gather = CudaCommunicator.all_gatherv
    original_forward = MoERunner._forward_impl
    # Preserve composition: this candidate cannot silently bypass an earlier
    # custom gather transport implementation.
    source = inspect.getsource(original_gather)
    if 'def _all_gather_single' not in source or 'output_tensor = torch.empty' not in source:
        raise RuntimeError('Unqualified all_gatherv implementation; refuse to bypass its transport')
    _pool = ScratchPool(max_cached_bytes=max_cached_bytes)
    max_rows = int(max_rows)
    if max_rows < 1:
        raise ValueError('max_rows must be positive')

    def forward(self, *args, **kwargs):
        if not _eligible_runner(self) or torch.cuda.is_current_stream_capturing():
            return original_forward(self, *args, **kwargs)
        scope = _Scope(_owner())
        token = _scope.set(scope)
        _stats['scopes'] += 1
        try:
            result = original_forward(self, *args, **kwargs)
            if _leaks_scratch(result, scope.leases):
                raise RuntimeError('A MoE output aliases scoped gather input or is deferred; reuse is not qualified')
            return result
        finally:
            # Both B12X expert computation and combine have enqueued all uses.
            consumer = torch.cuda.current_stream()
            for lease in scope.leases:
                lease.release(consumer)
            _scope.reset(token)

    def gather(self, input_, dim=0, sizes=None):
        scope = _scope.get()
        if scope is None:
            return original_gather(self, input_, dim, sizes)
        if torch.cuda.is_current_stream_capturing():
            _stats['capture_fallback'] += 1
            return original_gather(self, input_, dim, sizes)
        inputs = [input_] if isinstance(input_, torch.Tensor) else list(input_)
        uniform = sizes is None or all(size == sizes[0] for size in sizes)
        comm = self.pynccl_comm
        if (dim != 0 or self.world_size != 4 or comm is None or comm.disabled
                or self._can_use_aiter_ag_rs(None if uniform else sizes)
                or uniform and should_nccl_symm_mem_ag_rs()):
            _stats['unsupported_fallback'] += 1
            return original_gather(self, input_, dim, sizes)
        if not inputs or any(t.device.type != 'cuda' or not t.is_contiguous() for t in inputs):
            return original_gather(self, input_, dim, sizes)
        call_index = scope.call_index; scope.call_index += 1
        stream = torch.cuda.current_stream(inputs[0].device)
        outputs = []
        for index, tensor in enumerate(inputs):
            rows = tensor.shape[0] * self.world_size if sizes is None else sum(sizes)
            if sizes is not None and (len(sizes) != 4 or sizes[self.rank_in_group] != tensor.shape[0]):
                raise ValueError('Gather input rows disagree with DP sizes')
            shape = (rows, *tensor.shape[1:])
            if rows > max_rows:
                _stats['capacity_fallback'] += 1
                # Existing leases remain held until scope exit. Fresh outputs
                # from the original path cannot alias persistent scratch.
                return original_gather(self, input_, dim, sizes)
            key = ('moe-gather', scope.owner, stream.cuda_stream,
                   self.unique_name if hasattr(self, 'unique_name') else id(self), call_index, index)
            lease = _pool.acquire(key, shape, tensor.dtype, tensor.device,
                                  capacity_shape=(max_rows, *shape[1:]), producer_stream=stream)
            if lease is None:
                _stats['capacity_fallback'] += 1
                return original_gather(self, input_, dim, sizes)
            scope.leases.append(lease); outputs.append(lease.tensor)
        if isinstance(input_, torch.Tensor):
            if uniform:comm.all_gather(outputs[0], inputs[0])
            else:comm.all_gatherv(outputs[0], inputs[0], sizes=sizes)
        else:
            comm.group_start()
            try:
                for output, tensor in zip(outputs, inputs):
                    if uniform:comm.all_gather(output, tensor)
                    else:comm.all_gatherv(output, tensor, sizes=sizes)
            finally:
                comm.group_end()
        _stats['pooled_tensors'] += len(outputs)
        return outputs[0] if isinstance(input_, torch.Tensor) else outputs

    CudaCommunicator.all_gatherv = gather
    MoERunner._forward_impl = forward
    _installed = True
    return status()


def status():
    return {'installed':_installed,'overlay':'moe_gather_scoped_reuse',
            'pool':_pool.status() if _pool else None,'counters':dict(_stats),
            'capture_policy':'original gather allocations; scratch excluded from CUDA graph capture'}

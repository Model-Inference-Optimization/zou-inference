"""Opaque FP8 communication op restricted to two DSv4 target SUM sites."""
import os

_installed = False
_reported = False
_torch = None


def install():
    global _installed, _torch
    if _installed:
        return
    import torch
    from vllm.distributed.communication_op import tensor_model_parallel_all_reduce
    from vllm.distributed import get_tp_group
    from vllm.utils.torch_utils import direct_register_custom_op
    import int8_transport as transport

    threshold = int(os.environ.get('PROSE_FP8_SUM_MIN_ROWS', '1024'))
    if threshold not in (1024, 2048, 4096):
        raise RuntimeError('Use a qualified FP8 row threshold')

    def implementation(x: torch.Tensor) -> torch.Tensor:
        global _reported
        if x.ndim != 2 or x.shape[0] < threshold:
            return tensor_model_parallel_all_reduce(x)
        if x.shape[1] != 4096 or x.dtype != torch.bfloat16 or not x.is_contiguous():
            raise RuntimeError('Unqualified FP8 communication input')
        group = get_tp_group()
        if group.world_size != 4:
            raise RuntimeError('FP8 communication requires TP4')
        if not _reported:
            import sys
            print('[prose-fp8-sum] active rows=' + str(x.shape[0]) +
                  ' scaled FP8 activation transport; native checkpoint',
                  file=sys.stderr, flush=True)
            _reported = True
        communicator = group.device_communicator.pynccl_comm
        return transport.all_reduce(x, communicator)

    def fake(x: torch.Tensor) -> torch.Tensor:
        return torch.empty_like(x)

    direct_register_custom_op(op_name='prose_fp8_tp_sum', op_func=implementation,
                              fake_impl=fake)
    _torch = torch
    _installed = True


def sum_activations(x):
    if not _installed:
        raise RuntimeError('FP8 communication op was not installed')
    return _torch.ops.vllm.prose_fp8_tp_sum(x)

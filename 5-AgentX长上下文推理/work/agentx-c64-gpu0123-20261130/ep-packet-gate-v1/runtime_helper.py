"""Exact runtime/context helpers extracted from the prior task4 AG/RS gate.

Only these lazy-import helpers are included; no old gate main or GPU selector.
"""
from contextlib import contextmanager
from types import SimpleNamespace

def import_runtime(args, rank, local_rank):
    import torch
    import torch.distributed as dist
    import vllm
    from vllm.config import ParallelConfig, SchedulerConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        destroy_distributed_environment, destroy_model_parallel,
        get_dp_group, get_ep_group, init_distributed_environment, initialize_model_parallel,
    )
    from vllm.forward_context import (
        DPMetadata, ForwardContext, override_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
        MoEPrepareAndFinalizeNaiveDPEPModular,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceContiguous, TopKWeightAndReduceDelegate, TopKWeightAndReduceNoOP,
    )
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import current_stream
    from vllm.v1.worker import ubatching
    torch.cuda.set_device(local_rank)
    # Match task3's qualified service envelope.  The synthetic gate must not
    # silently default to vLLM's 2048-token scheduler capacity: the real mixed
    # path reaches global DP rows up to 4*8192 and the AgRs persistent combine
    # domain is deliberately capacity-checked.
    config = VllmConfig(
        scheduler_config=SchedulerConfig(
            max_model_len=132099, is_encoder_decoder=False,
            max_num_batched_tokens=8192, max_num_seqs=32,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=4, data_parallel_rank=rank,
            enable_expert_parallel=True,
            all2all_backend="allgather_reducescatter",
            distributed_executor_backend="external_launcher",
            disable_custom_all_reduce=True,
        ),
    )
    return SimpleNamespace(**locals())

@contextmanager
def sizes_context(rt, sizes):
    cpu = rt.torch.tensor(sizes, dtype=rt.torch.int32, device="cpu")
    metadata = rt.DPMetadata(cpu)
    context = rt.ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={}, dp_metadata=metadata)
    with metadata.sp_local_sizes(sequence_parallel_size=1), rt.override_forward_context(context):
        yield context

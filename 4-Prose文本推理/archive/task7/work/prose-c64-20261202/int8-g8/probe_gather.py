"""Check real four-rank FP8 SUM, errors, graph replay, and end-to-end time."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
from datetime import timedelta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-4999a43b-76ae-f9dd-a4c5-beb59c73ed85,GPU-13b8329c-f202-f858-89cd-98c45b7a0fb7,GPU-90c256c7-017e-4b11-e7fc-cb7ef3426c72,GPU-ea6d22e5-3f7d-47f0-93bc-293adb57afc7'
    import torch
    import torch.distributed as dist
    from vllm.config import VllmConfig, ParallelConfig, set_current_vllm_config
    from vllm.distributed import (init_distributed_environment, initialize_model_parallel,
                                  get_tp_group, destroy_model_parallel,
                                  destroy_distributed_environment)
    import transport
    transport.all_reduce = transport.all_gather_reduce

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    torch.cuda.set_per_process_memory_fraction(0.04)
    init_distributed_environment(world_size=4,rank=rank,local_rank=rank,
        distributed_init_method='env://',backend='gloo',timeout=timedelta(seconds=90))
    ctx = set_current_vllm_config(VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=4)))
    ctx.__enter__()
    initialize_model_parallel(tensor_model_parallel_size=4)
    communicator = get_tp_group().device_communicator.pynccl_comm
    records = []
    generator = torch.Generator(device='cuda').manual_seed(7127 + rank)
    for rows in (192, 1024, 2048, 4096):
        x = torch.randn((rows,4096), device='cuda',dtype=torch.bfloat16,generator=generator)
        for distribution in ('normal','zeros','outliers'):
            if distribution == 'zeros':
                x.zero_()
            elif distribution == 'outliers':
                x.normal_(generator=generator)
                x[:,::257] *= 16
            reference = communicator.all_reduce(x)
            actual = transport.all_reduce(x,communicator)
            torch.cuda.synchronize()
            delta = (actual.float()-reference.float())
            norm = reference.float().norm().clamp_min(1e-12)
            relative_l2 = (delta.norm()/norm).item()
            max_absolute = delta.abs().max().item()
            assert torch.isfinite(actual).all()
            assert relative_l2 <= 0.06, (rows,distribution,relative_l2)
            if distribution == 'zeros':
                assert torch.count_nonzero(actual).item() == 0
            records.append({'rows':rows,'distribution':distribution,
                            'relative_l2':relative_l2,'max_abs':max_absolute})
        # Alternating graph timing includes max-reduction, encode, SUM, decode.
        x.normal_(generator=generator)
        for _ in range(3):
            communicator.all_reduce(x)
            transport.all_reduce(x,communicator)
        native_graph, fp8_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(native_graph):
            baseline = communicator.all_reduce(x)
        with torch.cuda.graph(fp8_graph):
            changed = transport.all_reduce(x,communicator)
        x.mul_(0.25).add_(rank * 0.125)
        native_graph.replay();fp8_graph.replay();torch.cuda.synchronize()
        graph_error = ((changed.float()-baseline.float()).norm()/baseline.float().norm()).item()
        assert graph_error <= 0.06
        digest=hashlib.sha256(changed.cpu().view(torch.uint8).numpy().tobytes()).hexdigest()
        hashes=[None]*4;dist.all_gather_object(hashes,digest);assert len(set(hashes))==1
        samples={'native':[],'fp8':[]}
        for repeat in range(5):
            for label, graph in ([('native',native_graph),('fp8',fp8_graph)] if repeat%2==0 else [('fp8',fp8_graph),('native',native_graph)]):
                dist.barrier()
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(30):graph.replay()
                b.record();b.synchronize()
                elapsed=torch.tensor(a.elapsed_time(b)*1000/30)
                dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
                samples[label].append(elapsed.item())
        records.append({'rows':rows,'changed_graph_error':graph_error,'samples_us':samples,
                        'speedup':statistics.median(samples['native'])/statistics.median(samples['fp8']),
                        'all_rank_hashes_equal':True})
        native_graph.reset();fp8_graph.reset()
    dist.barrier();destroy_model_parallel();destroy_distributed_environment();ctx.__exit__(None,None,None)
    if rank==0:
        with args.out.open('x') as stream:
            json.dump({'phase':'completed','activation_transport':'FP8 e4m3 with shared per-row scales',
                       'changes_numerics':True,'records':records,'clean_exit':True},stream,indent=2)
        print('FP8 communication qualification finished',flush=True)


if __name__=='__main__':
    main()

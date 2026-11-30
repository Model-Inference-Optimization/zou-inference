"""Four-rank eager mixed packet numerical gate; no service management.

Real variable-row NCCL transport, strided B12X, and BF16 ReduceScatter compared
with existing separate-FP8 path. Exact fields; unchanged project numerics.
"""
from __future__ import annotations
import argparse,gc,json,os,sys,traceback
from datetime import timedelta
from pathlib import Path
HERE=Path(__file__).resolve().parent
PATCHES=HERE.parent
sys.path.insert(0,str(PATCHES))
from packed_fp8_transport_research.fused import gpu_chain_gate as old
from packed_fp8_transport_research.fused import gpu_chain_project_gate as project
from packed_fp8_transport_research.fused.packet_layout import PacketLayout
from packed_fp8_transport_research.fused.chain_contracts import sizes_matrix
from packed_fp8_transport_research.fused.project_gate_contracts import PROJECT_LIMITS

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-gpu',action='store_true')
    p.add_argument('--sizes',default='2048,48,48,512;0,2048,512,512;2048,0,512,128;8192,8192,8192,8192')
    p.add_argument('--timeout-seconds',type=int,default=240)
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();matrix=sizes_matrix(args.sizes)
    if not args.run_gpu or os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7':
        raise RuntimeError('Explicit --run-gpu and coordinator-owned GPUs4-7 required')
    if int(os.environ.get('WORLD_SIZE','0'))!=4 or int(os.environ.get('LOCAL_WORLD_SIZE','0'))!=4:
        raise RuntimeError('Use single-node four-rank torchrun')
    if not args.output_dir.resolve().is_relative_to(HERE):
        raise ValueError('Evidence must stay under isolated mixed packet candidate')
    rank,local_rank=int(os.environ['RANK']),int(os.environ['LOCAL_RANK'])
    base=old.load_base();ev=base.Evidence(args.output_dir,rank);helper=base.import_helpers();rt=None
    try:
        sys.path[:0]=[str(PATCHES/'agrs_fp8_research'),str(PATCHES/'b12x_research'),
            str(PATCHES/'b12x_research/fusion_research'),str(PATCHES/'b12x_research/planner_research')]
        rt=helper.import_runtime(args,rank,local_rank);t=rt.torch;device=t.device('cuda',local_rank)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4,rank=rank,local_rank=local_rank,
                timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend='nccl');rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            init_workspace_manager(device,num_ubatches=1,num_lanes=2)
            overlay=helper.load_overlay();overlay.install()
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner,fusion_entry,task3_b12x_global_model_integration,entry,source_quant
            from packed_fp8_transport_research.fused import source_quant_packet as producer,consumer_entry as consumer
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH='1',TASK3_B12X_EP_FUSED_MAP='1',TASK3_AGRS_FP8_RESEARCH='1')
            adapter.install();ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy='ownership')
            task3_b12x_global_model_integration.install();entry.install()
            prepared=base.make_weights(t,fused_moe,device,rank)
            mapping=t.full((256,),-1,dtype=t.int32,device=device)
            mapping[t.arange(rank,256,4,device=device)]=t.arange(64,dtype=t.int32,device=device)
            experts=adapter.make_numerical_test_experts(prepared,mapping,topk=6);experts.__class__=entry.experts_class()
            pf=rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            reducer=rt.TopKWeightAndReduceNoOP();activation=MoEActivation.SILU
            records=[]
            for i,counts in enumerate(matrix):
                for dtype in (t.int32,t.int64):
                    chain=project.GateChain(rt,helper,overlay,entry,source_quant,producer,consumer,
                        PacketLayout,experts,pf,prepared,mapping,reducer,activation,counts,dtype)
                    source_quant.warmup();producer.warmup(4096,6,chain.layout.id_bytes)
                    checks=[]
                    for repeat,route in enumerate(('random','rank0_only')):
                        inputs=project.make_inputs(base,t,device,counts,rank,9300+i*200+repeat*31,route,dtype)
                        expected=project.expected_fields(rt,chain,inputs)
                        snapshots={}
                        for kind in ('contiguous','fused'):
                            out=chain.run(kind,inputs)
                            snapshots[kind]=project.snapshot(t,out,chain.layout,expected,rank,route)
                        checked=helper.coordinated_check(rt,ev,f'mixed/{i}/{dtype}/{route}',
                            lambda:project.check_pair(t,snapshots['contiguous'],snapshots['fused']))
                        checks.append({'route':route,'checks':checked})
                        del snapshots,expected,out,inputs
                    record={'rank':rank,'counts':counts,'id_dtype':str(dtype),'passed':True,'checks':checks}
                    records.append(record);ev.emit('case_pass',**record)
                    del chain;gc.collect();rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            all_records=[None]*4;rt.dist.all_gather_object(all_records,records,group=rt.get_dp_group().cpu_group)
            if rank==0:
                report={'passed':True,'records_by_rank':all_records,'physical_gpus':[4,5,6,7],
                    'field_transport_bit_exact':True,'numerical_limits':PROJECT_LIMITS,
                    'mode':'eager large/variable rows, separate lanes, reverse receipt order',
                    'actual_worker_installation_tested':False,'formal_throughput':None}
                (args.output_dir/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
            ev.emit('complete',passed=True)
    except BaseException:
        ev.emit('failure',traceback=traceback.format_exc());raise
    finally:
        if rt is not None:rt.destroy_model_parallel();rt.destroy_distributed_environment()
        ev.handle.close()
if __name__=='__main__':main()

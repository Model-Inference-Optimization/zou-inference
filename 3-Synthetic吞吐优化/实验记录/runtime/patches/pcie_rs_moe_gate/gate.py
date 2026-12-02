"""Real packet/MoE partials, original NCCL RS versus PCIe BF16 RS.

CPU-inert until --run-gpu. This is a same-stream operator/lifecycle gate;
native DBO threads and full-model correctness/performance remain unqualified.
"""
from __future__ import annotations
import argparse, ast, gc, hashlib, json, os, sys, traceback
from pathlib import Path
from types import SimpleNamespace
from datetime import timedelta
sys.dont_write_bytecode = True
B = Path(__file__).resolve().parents[3]
P = B / 'runtime/patches'
ROWS = (32, 48, 64, 80, 96, 112, 128, 160)
ROUTES = ('random', 'rotating', 'rank0_only', 'one_active', 'zero')
PROJECT_LIMITS = {'relative_l2': 0.03, 'cosine': 0.999}


def source_paths():
    site = Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages')
    selected = [P / 'balanced_k4_packet_20261115/gpu_gate.py',
        P / 'packed_fp8_transport_research/fused/gpu_chain_gate.py',
        P / 'packed_fp8_transport_research/fused/project_gate_contracts.py',
        P / 'packed_fp8_transport_research/fused/source_quant_packet.py',
        P / 'packed_fp8_transport_research/fused/consumer_entry.py',
        P / 'packed_fp8_transport_research/fused/packet_impl.py',
        P / 'agrs_fp8_research/probe_distributed_fp8.py',
        P / 'agrs_fp8_research/source_quant.py',
        P / 'agrs_fp8_research/entry.py',
        P / 'agrs_async_nightly/agrs_async_nightly.py',
        P / 'agrs_async_nightly/cuda_microbench.py',
        P / 'b12x_research/planner_research/ownership_planner.py',
        P / 'materialized_fc1_regquant_20261115/integration.py']
    selected += list((P / 'packed_fp8_transport_research/fused').glob('*.py'))
    selected += list((site / 'flashinfer/comm/pcie_ipc_collectives').glob('*.py'))
    selected += [site / 'flashinfer/data/csrc/pcie_ipc_reduce_scatter.cu',
        site / 'flashinfer/data/include/flashinfer/comm/pcie_ipc_reduce_scatter.cuh',
        site / 'flashinfer/data/include/flashinfer/comm/pcie_ipc_common.cuh']
    return sorted(set(selected))


def source_manifest():
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths()}


def validate(args, environment):
    if tuple(int(x) for x in args.local_rows.split(',')) != ROWS:
        raise ValueError('fixed complete local row catalogue required')
    if args.repeats < 3 or args.input_groups < 2:
        raise ValueError('at least three repeats and two changed-input groups required')
    if args.output_dir is None or not args.output_dir.is_absolute() or not args.output_dir.is_relative_to(B / 'results') or '..' in args.output_dir.parts:
        raise ValueError('new explicit isolated result directory required')
    if args.output_dir == B / 'results':
        raise ValueError('result subdirectory required')
    if args.run_gpu:
        if environment.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3' or environment.get('WORLD_SIZE') != '4' or environment.get('LOCAL_WORLD_SIZE') != '4':
            raise ValueError('only physical GPUs 0,1,2,3 and four local ranks authorized')
        if environment.get('TRITON_INTERPRET') == '1':
            raise ValueError('real compiled GPU kernels required')
    return args.output_dir


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-gpu', action='store_true')
    parser.add_argument('--cpu-check', action='store_true')
    parser.add_argument('--local-rows', default=','.join(map(str, ROWS)))
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--input-groups', type=int, default=2)
    parser.add_argument('--timeout-seconds', type=int, default=180)
    parser.add_argument('--output-dir', type=Path)
    return parser.parse_args(argv)


def numerical(t, a, b):
    a, b = a.float().reshape(-1), b.float().reshape(-1)
    finite = bool(t.isfinite(a).all() and t.isfinite(b).all())
    an, bn = float(a.norm()), float(b.norm())
    rel = float((a-b).norm()) / max(bn, 1e-12)
    cos = float(t.dot(a,b)) / (an*bn) if an and bn else (1.0 if t.equal(a,b) else 0.0)
    return {'relative_l2': rel, 'cosine': cos, 'finite': finite,
        'max_abs': float((a-b).abs().max()), 'bit_exact': bool(t.equal(a,b)),
        'strict_allclose': bool(t.allclose(a,b,rtol=0.01,atol=0.01)),
        'passed': finite and rel <= PROJECT_LIMITS['relative_l2'] and cos >= PROJECT_LIMITS['cosine']}


def attach_oracle(rt, sample, rows):
    """Gather the actual real MoE BF16 partials, sum FP32 on CPU, slice rank."""
    gathered = [None] * 4
    rt.dist.all_gather_object(gathered, sample['partial'], group=rt.get_dp_group().cpu_group)
    result = []
    for lane in range(2):
        total = rt.torch.stack([x[lane].float() for x in gathered]).sum(0).to(rt.torch.bfloat16)
        oracle = total[rt.rank * rows:(rt.rank + 1) * rows].contiguous()
        result.append({'cross': numerical(rt.torch, sample['candidate'][lane], sample['output'][lane]),
            'native_oracle': numerical(rt.torch, sample['output'][lane], oracle),
            'candidate_oracle': numerical(rt.torch, sample['candidate'][lane], oracle)})
    return result


def main(argv=None):
    args = parse(argv)
    out = validate(args, os.environ)
    manifest = source_manifest()
    pinned = json.loads(Path(__file__).with_name('source-manifest.json').read_text())['sources']
    if manifest != pinned:
        raise RuntimeError('dependency source drift')
    if args.cpu_check or not args.run_gpu:
        for p in Path(__file__).parent.glob('*.py'): ast.parse(p.read_text())
        if any(name.split('.')[0] in ('torch','vllm','flashinfer') for name in sys.modules):
            raise AssertionError('CPU path imported GPU stack')
        print(json.dumps({'CPU_only': True, 'gpu_qualified': False, 'rows': ROWS, 'routes': ROUTES, 'limits': PROJECT_LIMITS}))
        return
    rank, local = int(os.environ['RANK']), int(os.environ['LOCAL_RANK'])
    # This harness intentionally reuses the reviewed experiment loader. Root must
    # provide the isolated runtime PYTHONPATH and short TMPDIR, never shared caches.
    sys.path[:0] = [str(P), str(P/'agrs_fp8_research'), str(P/'b12x_research'),
        str(P/'b12x_research/fusion_research'), str(P/'b12x_research/planner_research')]
    from balanced_k4_packet_20261115 import gpu_gate as g
    from packed_fp8_transport_research.fused import gpu_chain_gate as old
    from packed_fp8_transport_research.fused.packet_layout import PacketLayout
    base = old.load_base()
    # Evidence constructor refuses existing rank files. Parent creates a fresh
    # run directory before torchrun; this script never touches other runs.
    ev = base.Evidence(out, rank)
    helper = base.import_helpers()
    rt = None
    workspaces = []
    completed = False
    records, schedule = [], []
    try:
        rt = helper.import_runtime(args, rank, local)
        t = rt.torch
        t.set_num_threads(2)
        device = t.device('cuda', local)
        with rt.set_current_vllm_config(rt.config):
            rt.init_distributed_environment(world_size=4, rank=rank, local_rank=local, timeout=timedelta(seconds=args.timeout_seconds))
            rt.initialize_model_parallel(backend='nccl'); rt.current_stream()
            from vllm.v1.worker.workspace import init_workspace_manager
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
            from b12x.moe import fused_moe
            from flashinfer.comm.pcie_ipc_collectives.reduce_scatter import PcieIpcReduceScatterWorkspace
            from flashinfer.comm.pcie_ipc_collectives.reduce_scatter_policy import PcieIpcReduceScatterLaunchConfig, PcieIpcReduceScatterVariant
            init_workspace_manager(device, num_ubatches=1, num_lanes=2)
            overlay = helper.load_overlay(); overlay.install()
            import b12x_ep_adapter_v2 as adapter
            import ownership_planner, fusion_entry, task3_b12x_global_model_integration, entry, source_quant
            from packed_fp8_transport_research.fused import source_quant_packet as producer, consumer_entry as consumer
            os.environ.update(TASK3_ENABLE_B12X_EP_RESEARCH='1', TASK3_B12X_EP_FUSED_MAP='1', TASK3_AGRS_FP8_RESEARCH='1')
            adapter.install(); ownership_planner.install_on_expert_class(adapter.Task3B12xEPExpertsV2,global_experts=256,strategy='ownership')
            task3_b12x_global_model_integration.install(); entry.install()
            prepared = base.make_weights(t,fused_moe,device,rank)
            mapping = t.full((256,),-1,dtype=t.int32,device=device)
            mapping[t.arange(rank,256,4,device=device)] = t.arange(64,dtype=t.int32,device=device)
            experts = adapter.make_numerical_test_experts(prepared,mapping,topk=6); experts.__class__ = entry.experts_class()
            from materialized_fc1_regquant_20261115.integration import install_factory
            fc1_state = install_factory(SimpleNamespace(model_runner=SimpleNamespace(model=None,cudagraph_manager=None)))
            pf = rt.MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=4)
            reducer = rt.TopKWeightAndReduceNoOP(); activation = MoEActivation.SILU
            peers = {str(i): bool(t.cuda.can_device_access_peer(local,i)) for i in range(4) if i != local}
            helper.coordinated_check(rt,ev,'peer-access',lambda: None if all(peers.values()) else (_ for _ in ()).throw(RuntimeError(peers)))
            # Independent mutable IPC state per lane. Both are used on the same
            # ordered gate stream; there is no claim of DBO communication overlap.
            for lane in range(2):
                workspaces.append(PcieIpcReduceScatterWorkspace(rt.get_ep_group().device_group,max(ROWS)*4096,
                    dtype=t.bfloat16,max_blocks=64,tune_batches=ROWS,tune_cache=str(out/f'no-tune-lane{lane}.json')))
            tactics = [PcieIpcReduceScatterLaunchConfig(8,256,PcieIpcReduceScatterVariant.FLAT_ONE_PACK),
                       PcieIpcReduceScatterLaunchConfig(8,256,PcieIpcReduceScatterVariant.FLAT_CYCLIC)]
            ev.emit('initialized',source_manifest=manifest,limits=PROJECT_LIMITS,peer_access=peers,
                geometry={'global_E':256,'local_E':64,'H':4096,'I':2048,'topk':6,'weight_source':'synthetic W4A8 MX'},
                transport_AG='unchanged original packet AG',candidate='same actual MoE partial snapshots -> PCIe BF16 RS',
                native_DBO_threads_qualified=False,fullmodel_qualified=False,tactics=[(int(x.variant),x.blocks,x.threads) for x in tactics])

            class RealPartialChain(g.GateChain):
                def __init__(self,*a,**kw):
                    super().__init__(*a,**kw)
                    self.candidate_buffers = {domain:[t.empty((self.counts[rank],4096),dtype=t.bfloat16,device=device) for _ in range(2)] for domain in ('eager','graph')}
                    self.tactic = None
                def run(self,kind,inputs):
                    result = super().run(kind,inputs)
                    domain = 'graph' if t.cuda.is_current_stream_capturing() else 'eager'
                    for lane in range(2):
                        workspaces[lane].reduce_scatter(result['partial'][lane],out=self.candidate_buffers[domain][lane],config=self.tactic)
                    result['candidate'] = [x.clone() for x in self.candidate_buffers[domain]]
                    result['candidate_ptrs'] = [x.data_ptr() for x in self.candidate_buffers[domain]]
                    return result

            def snapshot(chain,result,expected,route):
                # Native gate checks exact packet fields, padding, ownership and CPU snapshots.
                sample = g.snapshot(t,result,chain.layout,expected,rank,'random' if route=='zero' else route)
                sample['candidate'] = [x.detach().to(device='cpu',copy=True) for x in result['candidate']]
                sample['candidate_ptrs'] = result['candidate_ptrs']
                if route == 'zero' and any(t.count_nonzero(x).item() for key in ('partial','output','candidate') for x in sample[key]):
                    raise AssertionError('zero hidden input emitted nonzero output')
                return sample

            for rows in ROWS:
                counts=(rows,)*4
                for dtype in (t.int32,t.int64):
                    chain=RealPartialChain(rt,helper,overlay,entry,source_quant,producer,consumer,PacketLayout,experts,pf,prepared,mapping,reducer,activation,counts,dtype)
                    inputs=g.make_inputs(base,t,device,counts,rank,1000+rows,'random',dtype)
                    source_quant.warmup(); producer.warmup(4096,6,chain.layout.id_bytes)
                    with t.inference_mode():
                        chain.tactic=tactics[0]
                        warm=chain.run('fused',inputs); t.cuda.synchronize()
                        eager_ptrs=warm['partial_ptrs'];candidate_eager=warm['candidate_ptrs']
                        graphs,captured,pointers={},{},{}
                        for index,tactic in enumerate(tactics):
                            chain.tactic=tactic
                            graph=t.cuda.CUDAGraph()
                            before=chain.async_enqueues
                            with t.cuda.graph(graph,stream=rt.current_stream()): captured[index]=chain.run('fused',inputs)
                            if chain.async_enqueues!=before: raise AssertionError('eager receipt entered graph')
                            if set(captured[index]['partial_ptrs'])&set(eager_ptrs): raise AssertionError('native eager/graph domain alias')
                            if set(captured[index]['candidate_ptrs'])&set(candidate_eager): raise AssertionError('candidate eager/graph domain alias')
                            pointers[index]=g.pointer_signature(captured[index])
                            graphs[index]=graph
                        for group in range(args.input_groups):
                            for route_index,route in enumerate(ROUTES):
                                seed=5000+rows+group*137+route_index*31
                                fresh=g.make_inputs(base,t,device,counts,rank,seed,'random' if route=='zero' else route,dtype)
                                if route=='zero':
                                    for a,_,_ in fresh:a.zero_()
                                g.copy_inputs(inputs,fresh)
                                expected=g.expected_fields(rt,chain,inputs)
                                original=[[v.clone() for v in lane] for lane in inputs]
                                sample_bank={}
                                for mode in ('eager','graph'):
                                    for repeat in range(args.repeats):
                                        for index in ((0,1) if repeat%2==0 else (1,0)):
                                            chain.tactic=tactics[index]
                                            if mode=='eager': result=chain.run('fused',inputs)
                                            else:
                                                graphs[index].replay();result=captured[index]
                                                if g.pointer_signature(result)!=pointers[index]: raise AssertionError('graph pointers changed')
                                            t.cuda.synchronize()
                                            immutable=all(t.equal(a.view(t.uint8),b.view(t.uint8)) for lane,oldlane in zip(inputs,original) for a,b in zip(lane,oldlane))
                                            if not immutable:raise AssertionError('input mutated')
                                            sample=helper.coordinated_check(rt,ev,'snapshot',lambda: snapshot(chain,result,expected,route))
                                            checks=attach_oracle(rt,sample,rows)
                                            key=(mode,index)
                                            previous=sample_bank.setdefault(key,[])
                                            self_noise=[]
                                            for earlier in previous:
                                                self_noise.append({'native':[numerical(t,a,b) for a,b in zip(sample['output'],earlier['output'])],
                                                    'candidate':[numerical(t,a,b) for a,b in zip(sample['candidate'],earlier['candidate'])],
                                                    'partial':[numerical(t,a,b) for a,b in zip(sample['partial'],earlier['partial'])]})
                                            previous.append(sample)
                                            passed=all(x[k]['passed'] for x in checks for k in ('cross','candidate_oracle')) and all(x['passed'] for n in self_noise for v in n.values() for x in v)
                                            record={'rows':rows,'dtype':str(dtype),'group':group,'route':route,'mode':mode,'repeat':repeat,'tactic':index,
                                                'passed':passed,'checks':checks,'self_noise':self_noise,'input_immutable':immutable}
                                            ev.emit('case',**record);records.append(record);schedule.append([rows,str(dtype),group,route,mode,repeat,index])
                                # Replay after eager writes, independently for both tactics.
                                for index in range(2):
                                    chain.tactic=tactics[index]
                                    eager=chain.run('fused',inputs);t.cuda.synchronize()
                                    eager_sample=helper.coordinated_check(rt,ev,'interleaved-eager',lambda:snapshot(chain,eager,expected,route))
                                    graphs[index].replay();t.cuda.synchronize()
                                    graph_sample=helper.coordinated_check(rt,ev,'interleaved-graph',lambda:snapshot(chain,captured[index],expected,route))
                                    lifecycle={'native':[numerical(t,a,b) for a,b in zip(eager_sample['output'],graph_sample['output'])],
                                        'candidate':[numerical(t,a,b) for a,b in zip(eager_sample['candidate'],graph_sample['candidate'])]}
                                    record={'phase':'graph-eager-graph','rows':rows,'dtype':str(dtype),'group':group,'route':route,'tactic':index,
                                        'passed':all(x['passed'] for values in lifecycle.values() for x in values),'checks':lifecycle}
                                    ev.emit('case',**record);records.append(record);schedule.append([rows,str(dtype),group,route,'lifecycle',index])
                        del captured,graphs,chain,inputs,warm
                        gc.collect();t.cuda.synchronize();rt.dist.barrier(group=rt.get_dp_group().cpu_group)
            g.assert_order(rt,ev,helper,schedule)
            local_summary={'rank':rank,'passed':all(x['passed'] for x in records),'cases':len(records),'records':records}
            gathered=[None]*4;rt.dist.all_gather_object(gathered,local_summary,group=rt.get_dp_group().cpu_group)
            if rank==0:
                with (out/'summary.json').open('x') as f:json.dump({'passed':all(x['passed'] for x in gathered),'source_manifest':manifest,
                    'physical_gpus':[0,1,2,3],'project_limits':PROJECT_LIMITS,'records_by_rank':gathered,
                    'native_DBO_threads_qualified':False,'fullmodel_qualified':False,'throughput_score':None,
                    'original_cancellation_gate_failure_preserved':True},f,indent=2)
            completed=True
            passed=all(x['passed'] for x in gathered)
            ev.emit('complete',passed=passed)
    except BaseException:
        ev.emit('failure',traceback=traceback.format_exc());raise
    finally:
        if completed:
            rt.torch.cuda.synchronize()
            for workspace in reversed(workspaces):workspace.destroy()
            rt.destroy_model_parallel();rt.destroy_distributed_environment()
        ev.handle.close()
    if not passed: raise SystemExit(3)


if __name__=='__main__':main()

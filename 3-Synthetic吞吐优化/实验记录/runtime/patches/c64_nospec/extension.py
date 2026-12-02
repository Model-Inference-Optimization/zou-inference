"""Fresh DP4EP4 K0 worker: native q1 graphs and existing MoE packet math.

No K4 varlen, mixed-consensus, cohort scheduler, DSpark, or draft operators.
This module is inert until its worker hook is explicitly selected.
"""
import json,os,sys
from pathlib import Path
from fulltile_streams_research.extension import Task3PacketFullTileStreamsWorkerExtension

class NoSpecWorkerExtension(Task3PacketFullTileStreamsWorkerExtension):
    def init_worker_extension(self):
        v=self.vllm_config;p=v.parallel_config;s=v.scheduler_config
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Owned GPU0-3 only')
        if (v.speculative_config is not None or (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)!=(1,4,1)
            or not p.enable_expert_parallel or not p.enable_dbo
            or p.all2all_backend!='allgather_reducescatter'
            or (s.max_num_seqs,s.max_num_batched_tokens)!=(32,8576)):
            raise RuntimeError('Expected native nonspeculative TP1 DP4 EP4 DBO seq32 budget8576')
        runner=self.model_runner
        if getattr(runner,'model',None) is not None or getattr(runner,'cudagraph_manager',None) is not None:
            raise RuntimeError('Install in fresh worker before model and graph creation')
        if runner.speculator is not None or runner.num_speculative_steps!=0:
            raise RuntimeError('No draft model may be initialized')
        # Keeps 320K context workspace capacity only; no attention math change.
        from balanced_k4_20261115.context_workspace import install_context_workspace
        self._k0_workspace=install_context_workspace(self)
        # Installs packet+capture transport and fulltile prefill, without the
        # StructuralCombo/varlen/ragged/DSpark chain.
        super().init_worker_extension()
        from mixed_packet_20261114.overlay import install as install_mixed
        self._k0_mixed=install_mixed(v)
        from workspace_reuse_20261114.moe_gather import install as install_gather
        from gather_capacity_20261114.overlay import install as install_pool
        self._k0_gather=install_gather(max_rows=4*8576,max_cached_bytes=1024**3)
        self._k0_pool=install_pool(max_cached_bytes=1024**3)
        # Original FC1 intermediate quantization / BF16 FC2 semantics retained.
        package=Path(__file__).resolve().parent.parent
        gate_path=package.parents[1]/'references/materialized-fc1-gate.json'
        gate=json.loads(gate_path.read_text())
        if (gate.get('status')!='phase1_GPU_byte_exact_gate_passed' or len(gate.get('cases',[]))!=21
            or not all(x['exact_intermediate_bytes'] and x['guards'] for x in gate['cases'])
            or not all(t['experts']==64 for t in gate['timings'])):
            raise RuntimeError('Existing complete64expert FC1 gate required')
        from materialized_fc1_regquant_20261115.integration import install_factory
        self._k0_fc1=install_factory(self)
        from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as candidate
        from b12x.moe._shared.kernels import w4a8_phase1,dynamic
        from packed_fp8_transport_research.fused import packet_dynamic,packet_impl,worker_bootstrap
        if not all(m.W4A8MaterializedPhase1Kernel is candidate for m in (w4a8_phase1,dynamic,packet_dynamic)):
            raise RuntimeError('FC1 factory identity mismatch')
        if not getattr(packet_impl.b12x_compile,'_task3_materialized_regquant',False):
            raise RuntimeError('Packet FC1 compiler identity missing')
        self._k0_packet=worker_bootstrap.snapshot()
        if not self._k0_packet['installed']:raise RuntimeError('Packet transport not installed')
        print('[task3-k0] '+json.dumps(self._k0_packet),file=sys.stderr,flush=True)
    def task3_execution_pipeline_status(self):
        from packed_fp8_transport_research.fused.worker_bootstrap import snapshot
        from mixed_packet_20261114.overlay import status as mixed_status
        return dict(route='native K0 q1 target graph + existing custom DP4EP4 packet/B12X',
                    num_speculative_steps=self.model_runner.num_speculative_steps,
                    speculator_absent=self.model_runner.speculator is None,
                    packet=snapshot(),mixed=mixed_status(),fc1=self._k0_fc1,
                    native_q1_graph_qualified=False,full_model_quality_established=False)

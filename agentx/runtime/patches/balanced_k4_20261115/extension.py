"""Fresh-worker composition, original weights and FC2/route semantics."""
import json,sys
from pathlib import Path
from reuse_fusion_20261114.extension import Task3ReuseFusionWorkerExtension

class BalancedK4WorkerExtension(Task3ReuseFusionWorkerExtension):
    def init_worker_extension(self):
        from .context_workspace import install_context_workspace
        self._task3_context_workspace = install_context_workspace(self)
        from .binding import install
        self._task3_k4_binding=install()
        super().init_worker_extension()
        print("[task3-balanced-k4] "+json.dumps(self._task3_k4_binding),file=sys.stderr,flush=True)
        gate_path=Path('/home/zoujiarui/aiinfra/task4/references/materialized-fc1-gate.json')
        gate=json.loads(gate_path.read_text())
        if (gate.get('status')!='phase1_GPU_byte_exact_gate_passed'
                or len(gate.get('cases',[]))!=21
                or not all(x['exact_intermediate_bytes'] and x['guards'] for x in gate['cases'])
                or not all(t['experts']==64 for t in gate['timings'])):
            raise RuntimeError('Complete 64-expert FC1 intermediate-byte gate required')
        from materialized_fc1_regquant_20261115.integration import install_factory
        self._task3_fc1_state=install_factory(self)
        from materialized_fc1_regquant_20261115.phase1_register import W4A8MaterializedPhase1Kernel as candidate
        from b12x.moe._shared.kernels import w4a8_phase1,dynamic
        from packed_fp8_transport_research.fused import packet_dynamic,packet_impl
        if not all(m.W4A8MaterializedPhase1Kernel is candidate for m in (w4a8_phase1,dynamic,packet_dynamic)):
            raise RuntimeError('An active FC1 frontend still binds the old factory')
        wrapped=packet_impl.b12x_compile
        if not getattr(wrapped,'_task3_materialized_regquant',False):
            raise RuntimeError('Packet frontend compile identity missing')
        self._task3_fc1_compile_calls=0
        def observed_compile(func,*args,**kwargs):
            phase1=getattr(getattr(func,'_kernel',None),'materialized_phase1_kernel',None)
            active=isinstance(phase1,candidate) and phase1.task3_register_epilogue
            result=wrapped(func,*args,**kwargs)
            if active:
                self._task3_fc1_compile_calls+=1
                if self._task3_fc1_compile_calls<=4:
                    print('[task3-fc1-compiled] '+json.dumps({'count':self._task3_fc1_compile_calls,'factory':type(phase1).__module__,'source_digest':self._task3_fc1_state['compile_spec_source_digest']}),file=sys.stderr,flush=True)
            return result
        observed_compile._task3_materialized_regquant=True
        import b12x
        package_root=Path(b12x.__file__).resolve().parent
        for module in tuple(sys.modules.values()):
            path=getattr(module,'__file__',None)
            if not path or not (Path(path).resolve().is_relative_to(Path('/home/zoujiarui/aiinfra/task4')) or Path(path).resolve().is_relative_to(package_root)):continue
            for name in ('compile','b12x_compile'):
                if getattr(module,name,None) is wrapped:setattr(module,name,observed_compile)
        self._task3_fc1_state.update(operator_gate=str(gate_path),GPU_gate_passed=True,loaded_packet_factory_verified=True)
        print('[task3-fc1-packet-combo] '+json.dumps(self._task3_fc1_state),file=sys.stderr,flush=True)

    def task3_execution_pipeline_status(self):
        result=super().task3_execution_pipeline_status()
        from .ragged_overlay import status
        result["ragged"]=status()
        result["balanced_k4"]=self._task3_k4_binding
        result['fc1_register_epilogue']={**self._task3_fc1_state,'compile_calls_not_runtime_launches':self._task3_fc1_compile_calls}
        return result

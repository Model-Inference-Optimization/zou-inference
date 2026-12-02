"""Fresh native EP diagnostic worker; no legacy worker ancestors."""
from hashlib import sha256
import json
import os
from pathlib import Path
from . import integration,target_probe


class NativeEPDiagnosticBase:
    def init_worker_extension(self):
        if os.environ.get('TASK4_EP_DIAG')!='1'or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3'or os.environ.get('B12X_W4A8_TINY_DECODE')!='0':raise RuntimeError('Explicit0123diagnostic')
        p=self.vllm_config.parallel_config;c=self.vllm_config
        if(p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)!=(1,4,1)or not p.enable_expert_parallel or p.enable_dbo or p.enable_eplb:raise RuntimeError('Native TP1DP4EP4 noDBO/EPLB contract')
        if c.model_config.model!='/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'or c.model_config.max_model_len!=327680:raise RuntimeError('Official model/context')
        if c.scheduler_config.max_num_seqs!=32 or c.scheduler_config.max_num_batched_tokens!=8576 or(c.speculative_config.method,c.speculative_config.num_speculative_tokens)!=('dspark',5):raise RuntimeError('NativeK5 diagnostic shape')
        if p.worker_extension_cls!='epdiag.worker.DeterministicEPProbeWorker':raise RuntimeError('Exactdiagnosticextension')
        integration.verify()
        from . import attention_workspace
        self._epdiag_workspace=attention_workspace.install(self)
        from . import indexer_cap,reserve
        cap=indexer_cap.install();headroom=reserve.install()
        self._epdiag_activation=dict(active=True,pid=os.getpid(),data_parallel_rank=p.data_parallel_rank,launch_generation=os.environ['TASK4_LAUNCH_GENERATION'],installer=cap,reserve=headroom,formal_eligible=False)
        print('[task4-indexer-call-cap] '+json.dumps(self._epdiag_activation),flush=True)
        self._epdiag=integration.install()
        from fc1det.integration import install
        self._epdiag_fc1=install(self)


class DeterministicEPProbeWorker(NativeEPDiagnosticBase):
    def init_worker_extension(self):
        super().init_worker_extension()
        state=target_probe.install(self)
        print('[epdiag-deterministic] '+json.dumps(dict(self._epdiag,rank=self.vllm_config.parallel_config.data_parallel_rank,pid=os.getpid(),target_probe=state,attention_workspace=self._epdiag_workspace)),flush=True)
    def task4_target_probe_arm(self,stage,output,prompts):return target_probe.arm(stage,output,prompts)
    def task4_target_probe_disarm(self):return target_probe.disarm()
    def task4_target_probe_status(self):return target_probe.status()
    def epdiag_status(self):
        runner=self.model_runner;models=[('target',runner.get_model())]
        draft=getattr(getattr(runner,'speculator',None),'model',None)
        if draft is not None:models.append(('draft',draft))
        providers=[]
        for role,model in models:
            for name,layer in model.named_modules():
                provider=getattr(layer,'b12x_warmup_provider',None)
                if provider is None:continue
                plans=[]
                for key,plan in provider._plans.items():
                    lp=plan.launch_plan;spec=[s for s in plan._core_workspace_plan.tensor_specs if s.name=='route_output']
                    plans.append(dict(key=repr(key),deterministic=lp.deterministic_output,implementation=lp.implementation,route_shape=list(spec[0].shape)if len(spec)==1 else None,scratch_bytes=__import__('vllm.model_executor.layers.fused_moe.b12x',fromlist=['_b12x_scratch_nbytes'])._b12x_scratch_nbytes(plan)))
                if not getattr(provider,'_epdiag',False)or not plans or any(not x['deterministic']or x['implementation']!='dynamic'for x in plans):raise RuntimeError('Actual EP target/draft provider plans differ')
                providers.append(dict(role=role,layer=name,provider=type(provider).__name__,plans=plans))
        if not providers or{r['role']for r in providers}!={'target','draft'}:raise RuntimeError('Targetanddraft actualprovider evidence required')
        from fc1det.integration import status
        return dict(activation=self._epdiag_activation,integration=integration.status(),providers=providers,target_probe=target_probe.status(),fc1_regquant=status(),formal_eligible=False)

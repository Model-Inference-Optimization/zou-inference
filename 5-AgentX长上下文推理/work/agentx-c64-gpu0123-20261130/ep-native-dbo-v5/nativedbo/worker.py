"""Fresh explicit deterministic native EP+async2DBO worker, no legacy init."""
import json,os
from pathlib import Path
from .contracts import W,PACKAGE,verify,sha,require
from . import agrs,aligned,zero_query,selectors

WORKER='nativedbo.worker.NativeDBOWorker'


class NativeDBOWorker:
    def init_worker_extension(self):
        require(os.environ.get('TASK4_NATIVE_DBO')=='1'and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3','Fresh explicit physical0123 nativeDBO')
        require(os.environ.get('VLLM_DBO_COMM_SMS')=='0','Full physical SM metadata and DeepGEMM launch must agree')
        c=self.vllm_config;p=c.parallel_config;r=self.model_runner
        require(p.worker_extension_cls==WORKER,'Exact fresh nativeDBO worker')
        require((p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)and p.enable_expert_parallel and p.enable_dbo and p.num_ubatches==2 and not p.enable_eplb,'Exact2DBO EP4 topology')
        require(p.dbo_decode_token_threshold==p.dbo_prefill_token_threshold==256,'ExactreviewedDBO256')
        require(c.model_config.model=='/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731'and c.model_config.max_model_len==327680,'Official0731 model')
        require(c.scheduler_config.max_num_seqs==32 and c.scheduler_config.max_num_batched_tokens==8576 and(c.speculative_config.method,c.speculative_config.num_speculative_tokens)==('dspark',5),'Original8576/K5/32')
        require(getattr(r,'model',None)is None and getattr(r,'cudagraph_manager',None)is None,'Beforemodel/profile/graphs')
        verify()
        from vllm.config.vllm import VllmConfig
        require(getattr(VllmConfig,'_task4_native_dbo_config_compat',False),'Exact early config compatibility extension required')
        from epdiag import integration,target_probe,indexer_cap,reserve,attention_workspace
        require(Path(integration.__file__).resolve()==W/'ep-native-deterministic-v2/epdiag/integration.py','Exact native EP workspace provider origin')
        # These reusable source-pinned functions have no old noDBO assertion.
        # Fresh worker owns its explicit DBO contract instead of spoofing config.
        self._epdiag_workspace=attention_workspace.install(self)
        cap=indexer_cap.install();headroom=reserve.install();self._epdiag=integration.install()
        self._epdiag_activation=dict(active=True,pid=os.getpid(),data_parallel_rank=p.data_parallel_rank,launch_generation=os.environ['TASK4_LAUNCH_GENERATION'],installer=cap,reserve=headroom,formal_eligible=False)
        print('[task4-indexer-call-cap] '+json.dumps(self._epdiag_activation),flush=True)
        from fc1det import integration as fc1
        self._fc1=fc1.install(self)
        self._aligned=aligned.install();self._zero_query=zero_query.install();self._agrs=agrs.install()
        self._selectors=selectors.install(self,os.environ['TASK4_STABLE_CUTOFF_GATE'],os.environ['TASK4_STABLE_DECODE_GATE'])
        target=target_probe.install(self)
        from moestream import runtime
        path=Path(agrs.__file__).resolve();entry=dict(module='vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep',**{'class':'MoEPrepareAndFinalizeNaiveDPEPModular'},function_module=agrs.__name__,path=str(path),sha256=sha(path))
        contract=dict(deterministic_native_ep=True,receiver_waits_preserved=True,prepare_async=dict(entry),finalize_async=dict(entry))
        self._moe=runtime.install(self,os.environ['TASK4_MOE_ADMISSION_RECEIPT'],os.environ['TASK4_MOE_ADMISSION_SHA256'],parent_contract=contract)
        print('[epdiag-deterministic] '+json.dumps(dict(self._epdiag,rank=p.data_parallel_rank,pid=os.getpid(),target_probe=target,attention_workspace=self._epdiag_workspace,DBO=True)),flush=True)
        print('[nativedbo] '+json.dumps(dict(active=True,rank=p.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],async_agrs=True,DBO=True,source_manifest=sha(PACKAGE/'manifest.json'))),flush=True)

    def task4_target_probe_arm(self,stage,output,prompts):
        from epdiag import target_probe
        return target_probe.arm(stage,output,prompts)
    def task4_target_probe_disarm(self):
        from epdiag import target_probe
        return target_probe.disarm()
    def task4_target_probe_status(self):
        from epdiag import target_probe
        return target_probe.status()
    def epdiag_status(self):
        # Reuse unchanged diagnostic report method, never old init contract.
        from epdiag.worker import DeterministicEPProbeWorker
        return DeterministicEPProbeWorker.epdiag_status(self)
    def task4_native_dbo_begin_validation(self):return selectors.begin_validation()
    def task4_native_dbo_status(self,directory=None):
        from moestream import runtime
        from fc1det import integration as fc1
        from epdiag import target_probe
        result=dict(active=True,rank=self.vllm_config.parallel_config.data_parallel_rank,generation=os.environ['TASK4_LAUNCH_GENERATION'],selectors=selectors.status(),moe=runtime.status(),fc1=fc1.status(),target_probe=target_probe.status(),formal_eligible=False)
        if directory is not None:
            p=Path(directory).resolve();base=PACKAGE.parents[2]/'results'/result['generation']
            require(p.parent==base and p.name.startswith('dbo-status-'),'Own fresh status export')
            p.mkdir(exist_ok=True)
            with(p/('rank'+str(result['rank'])+'.json')).open('x')as f:json.dump(result,f,indent=2)
        return result

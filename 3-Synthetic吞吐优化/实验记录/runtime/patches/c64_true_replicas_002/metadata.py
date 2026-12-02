"""Isolated native PP2DP1 capacity and readonly metadata for two services."""
from pathlib import Path
import datetime,hashlib,json,os
ROOT=Path(__file__).resolve().parents[3]
RUN='true-replicas-pp2-k4-002'
NATIVE_SHA='6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3'

def replica():
    value=int(os.environ['TASK4_REPLICA_INDEX']);assert value in (0,1)
    assert os.environ['CUDA_VISIBLE_DEVICES']==('0,1' if value==0 else '2,3')
    return value

class TrueReplicaPP2Extension:
    def init_worker_extension(self):
        from .capacity import workspace_capacity
        import vllm.models.deepseek_v4.nvidia.flashinfer_sparse as native
        from vllm.distributed import get_pp_group
        pc=self.vllm_config.parallel_config;sc=self.vllm_config.scheduler_config;sp=self.vllm_config.speculative_config;mc=self.vllm_config.model_config
        assert pc.pipeline_parallel_size==2 and pc.tensor_parallel_size==pc.data_parallel_size==1
        assert not pc.enable_expert_parallel and not pc.use_ubatching and not pc.enable_dbo
        assert os.environ.get('TASK4_RUNTIME')=='0' and not any(k.startswith('TASK3_') for k in os.environ)
        assert os.environ.get('VLLM_PP_LAYER_PARTITION')=='23,20'
        assert sc.max_num_seqs==32 and sc.max_num_batched_tokens==8576 and mc.max_model_len==327680
        assert sp.method=='dspark' and sp.num_speculative_tokens==4
        assert hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest()==NATIVE_SHA
        assert native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE==128*1024**2 and not native._flashinfer_dsv4_workspace_by_device
        capacity=workspace_capacity(max_requests=32,speculative_tokens=4,heads=64,window=128,index_topk=512,max_model_len=327680)
        assert capacity['reserved_bytes']==432*1024**2
        native._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=capacity['reserved_bytes']
        directory=ROOT/'results'/RUN/f'replica{replica()}'
        with (directory/f'workspace-init-pp{get_pp_group().rank_in_group}.json').open('x') as f:json.dump({'capacity':capacity,'operator_math_modified':False,'GPU_tensor_allocated_by_hook':False,'native_source_sha256':NATIVE_SHA},f,indent=2)

    def true_replica_metadata(self,label='startup-001'):
        assert label and all(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in label)
        import torch
        from vllm.distributed import get_pp_group,get_tp_group,get_dp_group
        pc=self.vllm_config.parallel_config;mr=self.model_runner;pp=get_pp_group();tp=get_tp_group();dp=get_dp_group();index=replica()
        assert pc.pipeline_parallel_size==2 and pc.tensor_parallel_size==pc.data_parallel_size==1
        assert pp.world_size==2 and tp.world_size==dp.world_size==1 and not pc.enable_expert_parallel
        assert torch.cuda.current_device()==pp.rank_in_group
        def describe(model):
            if model is None:return None
            inner=getattr(model,'model',model);storages={};backends=[]
            def storage(t):
                if isinstance(t,torch.Tensor) and t.device.type=='cuda' and t.numel():
                    owner=t.untyped_storage();storages[(str(t.device),owner.data_ptr())]=owner.nbytes()
            for t in list(model.parameters())+list(model.buffers()):storage(t)
            for name,layer in model.named_modules():
                method=getattr(layer,'quant_method',None);kernel=getattr(method,'moe_kernel',None);experts=getattr(kernel,'fused_experts',None)
                if experts is None:continue
                parallel=getattr(getattr(experts,'moe_config',None),'moe_parallel_config',None)
                owner=getattr(experts,'_prepared_experts',None);tensors=[]
                for key in ('w1_fp4','w2_fp4','w1_scale','w2_scale','w1_scale_interleaved','w2_scale_interleaved'):
                    t=getattr(owner,key,None)
                    if isinstance(t,torch.Tensor):storage(t);tensors.append({'name':key,'shape':list(t.shape),'bytes':t.untyped_storage().nbytes(),'dtype':str(t.dtype)})
                backends.append({'name':name,'class':type(experts).__module__+'.'+type(experts).__qualname__,'quant_mode':getattr(experts,'_quant_mode',None),'source_format':getattr(experts,'_source_format',None),'parallel':None if parallel is None else {k:getattr(parallel,k) for k in ('tp_size','dp_size','ep_size','use_ep')},'prepared':tensors})
            return {'class':type(model).__module__+'.'+type(model).__qualname__,'start_layer':getattr(inner,'start_layer',None),'end_layer':getattr(inner,'end_layer',None),'num_layers':len(getattr(inner,'layers',[])),'aux':list(getattr(inner,'aux_hidden_state_layers',())),'unique_parameter_and_prepared_storage_bytes':sum(storages.values()),'backends':backends}
        spec=mr.speculator;target=describe(mr.model);draft=describe(getattr(spec,'model',None));assert (spec is not None)==pp.is_last_rank
        assert (target['start_layer'],target['end_layer'])==((0,23) if pp.rank_in_group==0 else (23,43))
        assert target['backends'] and all(x['parallel']=={'tp_size':1,'dp_size':1,'ep_size':1,'use_ep':False} for x in target['backends'])
        cg=mr.cudagraph_manager;kv=getattr(mr,'extensible_kv_cache',None)
        record={'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'pid':os.getpid(),'replica':index,'physical_gpu':int(os.environ['CUDA_VISIBLE_DEVICES'].split(',')[torch.cuda.current_device()]),'logical_gpu':torch.cuda.current_device(),'pp_rank':pp.rank_in_group,'configured':{'pp':pc.pipeline_parallel_size,'dp':pc.data_parallel_size,'tp':pc.tensor_parallel_size,'EP':pc.enable_expert_parallel},'target':target,'draft':draft,'available_KV_bytes':getattr(self,'available_kv_cache_memory_bytes',None),'loaded_model_bytes':getattr(mr,'model_memory_usage',None),'allocated_bytes':torch.cuda.memory_allocated(),'reserved_bytes':torch.cuda.memory_reserved(),'graphs':{'mode':str(cg.cudagraph_mode),'captured':cg._graphs_captured},'kv_pool':None if kv is None else {'bytes_per_block':kv.bytes_per_block,'committed_blocks':kv.num_committed_blocks,'physical_bytes':kv.physical_bytes},'no_cross_replica_process_group':True,'metadata_only':True}
        directory=ROOT/'results'/RUN/f'replica{index}'/('metadata-'+label);directory.mkdir(exist_ok=True)
        with (directory/f'pp{pp.rank_in_group}.json').open('x') as f:json.dump(record,f,indent=2)
        return record

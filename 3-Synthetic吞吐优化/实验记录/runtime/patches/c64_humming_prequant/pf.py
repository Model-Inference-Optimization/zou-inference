"""Scoped PF subclass factory. Import is inert; only root activates fresh workers.

No native files are changed. Quantization uses original Humming kernels/config.
Native AgRs callbacks/finalize are reused; graph prepare explicitly calls self.
"""
from collections import Counter
from dataclasses import dataclass
from functools import wraps
import inspect,json,sys,weakref
from .policy import CAPACITY,H,SCHEMA,check_rows,pool_key,target,validate

_INSTANCES=weakref.WeakSet()
_STATE=None
_CLASS=None

@dataclass
class Storage:
    qbytes:object
    scales:object
    domain:str
    last_done:object=None

def build_class(D):
    """Dependencies injected for CPU contract tests; production uses real classes."""
    Base=D.Base
    class HummingMXFP8PrepareFinalize(Base):
        _c64_humming_prequant=True
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw)
            self._pq_quant=None;self._pq_experts=None;self._pq_stats=Counter();self._pq_observed={}
            _INSTANCES.add(self)
        def post_init_setup(self,ex):
            super().post_init_setup(ex)
            if type(ex) is not D.Experts or type(ex.quant_config) is not D.Quant:raise RuntimeError('Exact native HummingGroupedExperts/QuantConfig required')
            if ex.activation_config.clamp_limit!=10. or not ex.expects_unquantized_inputs:raise RuntimeError('Native experts scheme changed')
            if ex.compute_config.get('use_m_major_input_scale',False):raise RuntimeError('Rowmajor scale input required')
            validate(ex.moe_config,ex.quant_config)
            self._pq_quant=ex.quant_config;self._pq_experts=ex
            reserve_all_slots(D)
            self._pq_stats['post_init_setup']+=1
        def _quantize(self,a1,tw,ids,n,emap,weighted,q):
            if self._pq_quant is not q:raise RuntimeError('PF quant_config identity changed')
            if weighted or n!=256 or emap is None:raise RuntimeError('Unweighted global256 EP routes required')
            if self._lora_context is not None:raise RuntimeError('LoRA outside prequant transport')
            torch=D.torch
            if (a1.ndim!=2 or a1.shape[1]!=H or a1.dtype!=torch.bfloat16 or not a1.is_contiguous()):raise RuntimeError('Contiguous localBF16/H4096 required')
            rows=check_rows(int(a1.shape[0]))
            if (tuple(tw.shape)!=(rows,6) or tuple(ids.shape)!=(rows,6) or tw.dtype!=torch.float32 or ids.dtype not in (torch.int32,torch.int64)):raise RuntimeError('Global top6 routes changed')
            if not tw.is_contiguous() or not ids.is_contiguous():raise RuntimeError('Contiguous route arrays required')
            capturing=torch.cuda.is_current_stream_capturing();domain='graph' if capturing else 'eager'
            owner=D.manager().get_persistent_resource(pool_key(domain),lambda: allocate(D,domain))
            if owner.last_done is not None:
                if capturing:raise RuntimeError('Graph owner unexpectedly has eager completion')
                D.current_stream().wait_event(owner.last_done)
            qb=owner.qbytes[:rows];sc=owner.scales[:rows];aq=qb.view(torch.float8_e4m3fn)
            if rows:
                out,asc,secondary=D.process(q.w1_humming_config,inputs=a1,outputs=aq,group_scales=sc,layout='normal',m_major_scale=False)
                if out.data_ptr()!=aq.data_ptr() or asc.data_ptr()!=sc.data_ptr() or secondary is not None:raise RuntimeError('Native quantizer replaced persistent owner')
            self._pq_stats['quantize_python_calls_'+domain]+=1
            self._pq_stats['local_rows_'+domain]+=rows
            self._pq_observed={'domain':domain,'dispatch_dtype':'torch.uint8','restored_dtype':'torch.float8_e4m3fn','scale_dtype':'torch.int32','scale_shape':[rows,H//128],'scale_layout':'rowmajor fourUE8M0/word','local_capacity':CAPACITY,'payload_bytes_per_row':H+H//32,'native_experts_unchanged':True}
            return qb,sc,owner
        def _result(self,res):
            if not isinstance(res,(tuple,list)) or len(res)!=4:raise RuntimeError('Dispatch return changed')
            qb,tw,ids,extras=res
            if len(extras)!=1:raise RuntimeError('Exactly one packedscale extra required')
            sc=extras[0]
            if qb.dtype!=D.torch.uint8 or sc.dtype!=D.torch.int32 or tuple(qb.shape)!=(tw.shape[0],H) or tuple(sc.shape)!=(tw.shape[0],H//128):raise RuntimeError('Gathered FP8/scales misaligned')
            self._pq_stats['receive_python_calls']+=1
            return qb.view(D.torch.float8_e4m3fn),sc,None,ids,tw
        def prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
            group=D.agrs._ensure_agrs(self)
            qb,sc,owner=self._quantize(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config)
            capturing=D.torch.cuda.is_current_stream_capturing()
            with self._comm_region():
                res=group.dispatch(qb,topk_weights,topk_ids,is_sequence_parallel=self.is_sequence_parallel,extra_tensors=[sc])
            if not capturing:
                done=D.torch.cuda.Event();done.record(D.current_stream());owner.last_done=done
            self._pq_stats['prepare_sync_python_calls_'+('graph' if capturing else 'eager')]+=1
            return self._result(res)
        def prepare_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
            if D.torch.cuda.is_current_stream_capturing():
                # Do not delegate to c64_humming.agrs saved generic original.
                result=self.prepare(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
                self._pq_stats['prepare_async_capture_python_calls']+=1
                return None,lambda:result
            group=D.agrs._ensure_agrs(self)
            qb,sc,owner=self._quantize(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config)
            receipt=D.agrs._enqueue(lambda:group.dispatch(qb,topk_weights,topk_ids,is_sequence_parallel=self.is_sequence_parallel,extra_tensors=[sc]),(a1,qb,sc,topk_weights,topk_ids,owner.qbytes,owner.scales),a1.device)
            owner.last_done=receipt.done
            self._pq_stats['prepare_async_eager_python_calls']+=1
            def receive():return self._result(receipt.receive())
            return D.agrs._callbacks(receipt,receive)
    HummingMXFP8PrepareFinalize.__module__=__name__
    return HummingMXFP8PrepareFinalize

def allocate(D,domain):
    if D.manager().is_locked():raise RuntimeError('Prequant owner not reserved before workspace lock')
    device=D.manager()._device
    return Storage(D.torch.empty((CAPACITY,H),dtype=D.torch.uint8,device=device),D.torch.empty((CAPACITY,H//128),dtype=D.torch.int32,device=device),domain)

def reserve_all_slots(D):
    """Preallocate every native `(ubatch,lane)` slot, before lock/capture.

    Pinned private WorkspaceManager ABI: access its resource dictionaries only
    during single-threaded model construction. Runtime uses public lookup.
    Never fake ubatch IDs, unlock a live manager, or multiply owners by layer.
    """
    m=D.manager()
    if len(m._persistent_resources)!=m._num_ubatches*m._num_lanes:raise RuntimeError('Workspace slot ABI changed')
    for resources in m._persistent_resources:
        for domain in ('eager','graph'):
            key=pool_key(domain)
            if key not in resources:
                if m.is_locked():raise RuntimeError('Missing preallocated prequant slot/domain')
                resources[key]=allocate(D,domain)

def status():
    rows=[]
    for obj in list(_INSTANCES):rows.append({'class':type(obj).__name__,'configured':obj._pq_quant is not None,'python_calls_not_graph_replays':dict(obj._pq_stats),'observed':obj._pq_observed})
    return {'installation':_STATE,'instances':rows,'counters_include_capture_setup_not_replay_executions':True,'numerical_qualified':False,'formal_benchmark':False}

def install(worker):
    global _STATE,_CLASS
    if _STATE is not None:raise RuntimeError('Fresh process required; no repeated PF install')
    import os,torch,vllm
    if os.environ.get('SYN_HUMMING_PREQUANT')!='1':raise RuntimeError('Explicit prequant optin required')
    if getattr(worker.model_runner,'model',None) is not None:raise RuntimeError('Install only before fresh model load')
    cfg=worker.vllm_config;p=cfg.parallel_config
    if (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)!=(1,4,1) or not p.enable_expert_parallel:raise RuntimeError('TP1DP4EP4PP1 required')
    if cfg.scheduler_config.max_num_batched_tokens!=CAPACITY:raise RuntimeError('Local scheduler budget8576 required')
    from c64_humming import agrs
    if not agrs._INSTALLED:raise RuntimeError('Parent reviewed AgRs overlay required')
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import MoEPrepareAndFinalizeNaiveDPEPModular as Base
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
    from vllm.model_executor.layers.quantization.utils.humming.moe import HummingMoEQuantConfig
    from humming.forward import may_process_input
    from vllm.v1.worker.workspace import current_workspace_manager
    from vllm.utils.torch_utils import current_stream
    from types import SimpleNamespace
    from .integrity import verify
    pins=verify()
    D=SimpleNamespace(Base=Base,Experts=HummingGroupedExperts,Quant=HummingMoEQuantConfig,torch=torch,agrs=agrs,process=may_process_input,manager=current_workspace_manager,current_stream=current_stream)
    _CLASS=build_class(D)
    # Import all known production factory call sites before replacing aliases.
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.oracle import base as oracle_base
    from vllm.model_executor.layers.quantization.utils.humming import moe as humming_moe
    original=all2all_utils.maybe_make_prepare_finalize
    if hasattr(original,'__wrapped__'):raise RuntimeError('Unknown PF factory wrapper')
    sig=inspect.signature(original)
    @wraps(original)
    def make(*a,**kw):
        args=sig.bind(*a,**kw);args.apply_defaults();moe=args.arguments['moe'];q=args.arguments['quant_config']
        pf=original(*a,**kw)
        if not target(moe):return pf
        if type(q) is not HummingMoEQuantConfig:raise RuntimeError('Expected actual HummingMoEQuantConfig')
        validate(moe,q)
        if args.arguments['use_monolithic'] or type(pf) is not Base:raise RuntimeError('Selected native PF differs')
        new=_CLASS(is_sequence_parallel=pf.is_sequence_parallel,num_dispatchers=pf.num_dispatchers())
        if pf._lora_context is not None:raise RuntimeError('LoRA outside candidate')
        return new
    aliases=[];native_root=vllm.__path__[0]
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if not path or not str(path).startswith(str(native_root)+'/'):continue
        for name,value in list(vars(module).items()):
            if value is original:setattr(module,name,make);aliases.append(module.__name__+'.'+name)
    for module in (all2all_utils,oracle_base,humming_moe):
        if getattr(module,'maybe_make_prepare_finalize',None) is not make:raise RuntimeError('Production PF alias not rebound '+module.__name__)
    _STATE={'source_pins':pins,'aliases':aliases,'native_experts_unchanged':True,'dispatch':'FP8uint8+packedUE8M0int32 rows','combine':'inherited BF16 native AgRs','capacity_local':CAPACITY,'pool_schema':list(SCHEMA),'per_layer_pool':False,'gpu_numerical_qualified':False,'full_model_quality_established':False}
    return status()

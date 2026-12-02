"""Scoped PF subclass; parent math, q/scales and finalize ownership unchanged."""
from dataclasses import dataclass
from functools import wraps
import inspect,sys,weakref
from .policy import CAPACITY,GLOBAL_CAPACITY,H,SCHEMA,pool_key,packet_stride,global_rows,target,validate,select_path
_INSTANCES=weakref.WeakSet()
_STATE=None
_CLASS=None
_POOL_LAYOUT=None
@dataclass
class SlotOrder:
    stream:object=None
    pending:bool=False

def order_key(domain):return (*pool_key(domain),'consumer-order')
def reserve_orders(D):
    m=D.manager()
    for resources in m._persistent_resources:
        for domain in ('eager','graph'):
            key=order_key(domain)
            if key not in resources:
                if m.is_locked():raise RuntimeError('Missing slot consumer-order guard')
                resources[key]=SlotOrder()

@dataclass
class PacketStorage:
    local:object
    q:object
    scale:object
    weight:object
    ids:object
    domain:str
    last_done:object=None
    stream:object=None
    pending:bool=False

def allocate(D,domain):
    m=D.manager()
    if m.is_locked():raise RuntimeError('Packet owner must be reserved before lock')
    t=D.torch;kw={'device':m._device,'dtype':t.uint8}
    return PacketStorage(t.empty((CAPACITY*4304,),**kw),t.empty((GLOBAL_CAPACITY,H),**kw),t.empty((GLOBAL_CAPACITY,128),**kw),t.empty((GLOBAL_CAPACITY,24),**kw),t.empty((GLOBAL_CAPACITY*48,),**kw),domain)

def reserve_all_slots(D):
    global _POOL_LAYOUT
    m=D.manager()
    if len(m._persistent_resources)!=m._num_ubatches*m._num_lanes:raise RuntimeError('Native workspace ABI changed')
    for resources in m._persistent_resources:
        for domain in ('eager','graph'):
            key=pool_key(domain)
            if key not in resources:
                if m.is_locked():raise RuntimeError('Missing reserved packet slot/domain')
                resources[key]=allocate(D,domain)
    count=sum(sum(pool_key(domain) in r for domain in ('eager','graph')) for r in m._persistent_resources)
    perowner=CAPACITY*4304+GLOBAL_CAPACITY*(H+128+24+48)
    _POOL_LAYOUT={'ubatches':m._num_ubatches,'lanes':m._num_lanes,'slot_domains':count,'packet_bytes_per_owner':perowner,'packet_persistent_bytes':count*perowner,'owners_shared_across_layers':True,'parent_qscale_bytes_separate':True}

def views(D,owner,rows,total,ids):
    stride=packet_stride(ids.element_size())
    packet=owner.local[:rows*stride].view(rows,stride)
    q=owner.q[:total];scale=owner.scale[:total].view(D.torch.int32)
    weight=owner.weight[:total].view(D.torch.float32)
    idview=owner.ids[:total*6*ids.element_size()].view(ids.dtype).view(total,6)
    if any(not t.is_contiguous() for t in (packet,q,scale,weight,idview)):raise RuntimeError('Only contiguous downstream owners qualified')
    return packet,(q,scale,weight,idview)

def build_class(D):
    Parent=D.parent_build(D)
    class HummingSinglePacketPrepareFinalize(Parent):
        _c64_humming_singlepacket=True
        def __init__(self,*a,**kw):
            super().__init__(*a,**kw);self._sp_observed={}
            _INSTANCES.add(self)
        def post_init_setup(self,ex):
            super().post_init_setup(ex);reserve_all_slots(D);reserve_orders(D)
        def _begin_order(self):
            capturing=D.torch.cuda.is_current_stream_capturing();domain='graph' if capturing else 'eager'
            def missing():raise RuntimeError('Consumer-order guard not reserved before lock')
            order=D.manager().get_persistent_resource(order_key(domain),missing)
            if order.pending:raise RuntimeError('Slot reused before prior receive, including fallback')
            stream=D.current_stream()
            if not capturing and order.stream is not None and order.stream!=stream:stream.wait_stream(order.stream)
            order.stream=stream
            return order
        def _route_plan(self,a1,ids):
            group=D.agrs._ensure_agrs(self);mgr=group.device_communicator.all2all_manager
            if type(mgr) is not D.AgRs:raise RuntimeError('Exact native AgRs manager required')
            comm=mgr._get_comm_group(self.is_sequence_parallel)
            sizes=mgr._get_sizes(int(a1.shape[0]),comm)
            total=global_rows(sizes,comm.rank_in_group,int(a1.shape[0]))
            path,reason=select_path(sizes)
            self._sp_observed={'selected_path':path,'selection_reason':reason,'counts':list(sizes),'global_rows':total,'id_dtype':str(ids.dtype),'native_count_semantics':True,'native_compute':True,'BF16_RS':True}
            self._pq_stats['transport_select_'+path]+=1
            return path,(comm,sizes,total)
        def _packet_start(self,a1,tw,ids,n,emap,weighted,q,plan):
            comm,sizes,total=plan
            capturing=D.torch.cuda.is_current_stream_capturing();domain='graph' if capturing else 'eager'
            owner=D.manager().get_persistent_resource(pool_key(domain),lambda:allocate(D,domain))
            if owner.pending:raise RuntimeError('Same packet slot reused before prior receive')
            stream=D.current_stream()
            # _begin_order already joins the old compute stream, including consumers.
            # AG done below separately protects comm's read of localpacket.
            owner.stream=stream
            if owner.last_done is not None:
                if capturing:raise RuntimeError('Graph owner contains eager event')
                stream.wait_event(owner.last_done)
            qb,sc,qowner=self._quantize(a1,tw,ids,n,emap,weighted,q)
            packet,fields=views(D,owner,int(a1.shape[0]),total,ids)
            if int(a1.shape[0]):D.pack(qb,sc.view(D.torch.uint8),tw.view(D.torch.uint8),ids.view(D.torch.uint8),packet,int(a1.shape[0]),packet.shape[1],6*ids.element_size())
            self._pq_stats['singlepacket_pack_python_calls_'+domain]+=1
            self._sp_observed.update({'selected_path':'packet','domain':domain,'dispatch_dtype':'torch.uint8','packet_stride':packet.shape[1],'id_dtype':str(ids.dtype),'counts':list(sizes),'global_rows':total,'one_native_AGV_API':True,'ragged_may_use_multiple_NCCL_broadcasts':True,'native_compute':True,'BF16_RS':True,'capacity_local':CAPACITY,'capacity_global':GLOBAL_CAPACITY})
            return owner,qowner,packet,fields,comm,sizes
        def _packet_receive(self,result,owner,fields,ids):
            total=sum(result[1]);gathered=result[0];stride=packet_stride(ids.element_size())
            if gathered.dtype!=D.torch.uint8 or tuple(gathered.shape)!=(total,stride) or not gathered.is_contiguous():raise RuntimeError('Native packet AGV output changed')
            if D.current_stream()!=owner.stream:raise RuntimeError('Receive moved away from slot compute stream')
            q,scale,weight,idview=fields
            D.unpack(gathered,q,scale.view(D.torch.uint8),weight.view(D.torch.uint8),idview.view(D.torch.uint8),total,stride,6*ids.element_size())
            owner.pending=False;self._pq_stats['singlepacket_receive_python_calls']+=1
            return q.view(D.torch.float8_e4m3fn),scale,None,idview,weight
        def prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
            order=self._begin_order()
            path,plan=self._route_plan(a1,topk_ids)
            if path=='multi':
                self._pq_stats['singlepacket_fallback_sync_python_calls']+=1
                return Parent.prepare(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
            owner,qowner,packet,fields,comm,sizes=self._packet_start(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,plan)
            capturing=D.torch.cuda.is_current_stream_capturing()
            with self._comm_region():result=(comm.all_gatherv(packet,dim=0,sizes=sizes),sizes)
            out=self._packet_receive(result,owner,fields,topk_ids)
            if not capturing:
                done=D.torch.cuda.Event();done.record(D.current_stream());owner.last_done=qowner.last_done=done
            self._pq_stats['singlepacket_sync_python_calls_'+('graph' if capturing else 'eager')]+=1
            return out
        def prepare_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant=False):
            if D.torch.cuda.is_current_stream_capturing():
                result=self.prepare(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
                self._pq_stats['singlepacket_async_capture_python_calls']+=1
                return None,lambda:result
            order=self._begin_order()
            path,plan=self._route_plan(a1,topk_ids)
            if path=='multi':
                self._pq_stats['singlepacket_fallback_async_python_calls']+=1
                order.pending=True
                hook,parent_receive=Parent.prepare_async(self,a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,defer_input_quant)
                consumed=False
                def receive_multi():
                    nonlocal consumed
                    if consumed:raise RuntimeError('Fallback receipt already consumed')
                    if D.current_stream()!=order.stream:raise RuntimeError('Fallback receive changed compute stream')
                    result=parent_receive();order.pending=False;consumed=True
                    return result
                return hook,receive_multi
            owner,qowner,packet,fields,comm,sizes=self._packet_start(a1,topk_weights,topk_ids,num_experts,expert_map,apply_router_weight_on_input,quant_config,plan)
            owner.pending=True;order.pending=True
            receipt=D.agrs._enqueue(lambda:(comm.all_gatherv(packet,dim=0,sizes=sizes),sizes),(a1,topk_weights,topk_ids,packet,owner,qowner,fields),a1.device)
            owner.last_done=qowner.last_done=receipt.done
            self._pq_stats['singlepacket_async_eager_python_calls']+=1
            consumed=False
            def receive():
                nonlocal consumed
                if consumed:raise RuntimeError('Packet receipt already consumed')
                result=receipt.receive();out=self._packet_receive(result,owner,fields,topk_ids);order.pending=False;consumed=True
                return out
            return D.agrs._callbacks(receipt,receive)
    HummingSinglePacketPrepareFinalize.__module__=__name__
    return HummingSinglePacketPrepareFinalize

def status():
    return {'installation':_STATE,'pool_layout':_POOL_LAYOUT,'instances':[{'class':type(o).__name__,'configured':o._pq_quant is not None,'quant_observed':o._pq_observed,'packet_observed':o._sp_observed,'python_calls_not_graph_replays':dict(o._pq_stats)} for o in list(_INSTANCES)],'numerical_qualified':False,'full_model_quality_established':False,'formal_score':None}

def install(worker):
    global _STATE,_CLASS
    if _STATE is not None:raise RuntimeError('Fresh process only')
    import os,torch,vllm
    if os.environ.get('SYN_HUMMING_SINGLEPACKET')!='1':raise RuntimeError('Explicit singlepacket optin required')
    if getattr(worker.model_runner,'model',None) is not None:raise RuntimeError('Install before model load')
    p=worker.vllm_config.parallel_config
    if (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)!=(1,4,1) or not p.enable_expert_parallel:raise RuntimeError('TP1DP4EP4PP1 required')
    if worker.vllm_config.scheduler_config.max_num_batched_tokens!=CAPACITY:raise RuntimeError('Budget8576 required')
    from c64_humming import agrs
    from c64_humming_prequant import pf as parent_pf
    if not agrs._INSTALLED or parent_pf._STATE is not None:raise RuntimeError('Use parent Humming base, not stacked prequant factory install')
    from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import MoEPrepareAndFinalizeNaiveDPEPModular as Base
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import HummingGroupedExperts
    from vllm.model_executor.layers.quantization.utils.humming.moe import HummingMoEQuantConfig
    from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
    from humming.forward import may_process_input
    from vllm.v1.worker.workspace import current_workspace_manager
    from vllm.utils.torch_utils import current_stream
    from types import SimpleNamespace
    from .integrity import verify
    from .kernels import pack_fields,unpack_fields
    pins=verify()
    D=SimpleNamespace(Base=Base,Experts=HummingGroupedExperts,Quant=HummingMoEQuantConfig,AgRs=AgRsAll2AllManager,torch=torch,agrs=agrs,process=may_process_input,manager=current_workspace_manager,current_stream=current_stream,parent_build=parent_pf.build_class,pack=lambda *a:pack_fields[(a[5],)](*a,8192),unpack=lambda *a:unpack_fields[(a[5],)](*a,8192))
    _CLASS=build_class(D)
    from vllm.model_executor.layers.fused_moe import all2all_utils
    from vllm.model_executor.layers.fused_moe.oracle import base as oracle_base
    from vllm.model_executor.layers.quantization.utils.humming import moe as humming_moe
    original=all2all_utils.maybe_make_prepare_finalize
    if hasattr(original,'__wrapped__'):raise RuntimeError('Do not stack another PF factory')
    sig=inspect.signature(original)
    @wraps(original)
    def make(*a,**kw):
        bound=sig.bind(*a,**kw);bound.apply_defaults();moe=bound.arguments['moe'];q=bound.arguments['quant_config']
        obj=original(*a,**kw)
        if not target(moe):return obj
        validate(moe,q)
        if type(q) is not HummingMoEQuantConfig or type(obj) is not Base or bound.arguments['use_monolithic'] or obj._lora_context is not None:raise RuntimeError('Native PF contract changed')
        return _CLASS(is_sequence_parallel=obj.is_sequence_parallel,num_dispatchers=obj.num_dispatchers())
    aliases=[];native_root=vllm.__path__[0]
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if not path or not str(path).startswith(str(native_root)+'/'):continue
        for name,value in list(vars(module).items()):
            if value is original:setattr(module,name,make);aliases.append(module.__name__+'.'+name)
    if any(getattr(m,'maybe_make_prepare_finalize',None) is not make for m in (all2all_utils,oracle_base,humming_moe)):raise RuntimeError('Production PF aliases not rebound')
    _STATE={'pins':pins,'aliases':aliases,'single_factory':True,'parent_quant_build_reused':True,'packet_schema':list(SCHEMA),'shape_policy':'positive-short-max160 or exactone4175with80elseparentFP8multi','per_layer_pool':False,'native_finalize_unchanged':True,'full_model_quality_established':False}
    return status()

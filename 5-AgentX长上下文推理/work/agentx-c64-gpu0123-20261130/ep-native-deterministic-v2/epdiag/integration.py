"""Fresh native EPv2 deterministic diagnostic, no legacy dispatch/fusion."""
from hashlib import sha256
import ast
import copy
import inspect
import json
import os
from pathlib import Path
from types import FunctionType,ModuleType

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
ADAPTER_SHA='6d7544209416f02cc1af995cbe51adc13fe68b71b1edce6dc02e07c4b3d69474'
_STATE=None


def verify():
    manifest=ROOT/'manifest.json'
    if sha256(manifest.read_bytes()).hexdigest()!=os.environ.get('TASK4_EP_DIAG_PACKAGE_SHA256'):raise RuntimeError('Exact fresh EP diagnostic package optin required')
    for name,want in json.loads(manifest.read_text())['files'].items():
        if sha256((ROOT/name).read_bytes()).hexdigest()!=want:raise RuntimeError('EP diagnostic package source drift '+name)
    for name,want in json.loads((ROOT/'native-pins.json').read_text()).items():
        if sha256(Path(name).read_bytes()).hexdigest()!=want:raise RuntimeError('Native EP diagnostic source drift '+name)


def clone_apply(original,execute):
    """Keep actual adapter validations/remap and super closure; replace final call."""
    source=(HERE/'adapter-source.txt').read_text()
    if sha256(source.encode()).hexdigest()!=ADAPTER_SHA:raise RuntimeError('Exact EPv2 source required')
    tree=ast.parse(source);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Task3B12xEPExpertsV2')
    node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='apply'))
    text='\n'.join(source.splitlines()[node.lineno-1:node.end_lineno])+'\n'
    old='''        if plan.launch_plan.deterministic_output:
            raise ValueError("B12x EP requires deterministic_output=False")'''
    new='''        if not plan.launch_plan.deterministic_output or plan.launch_plan.implementation != "dynamic":
            raise ValueError("EP diagnostic requires explicit deterministic dynamic plan")'''
    final='''        super().apply(
            output, hidden_states, w1, w2, local_weights, local_ids,
            activation, global_num_experts, None, a1q_scale, a2_scale,
            workspace13, raw[:kernel_bytes], expert_tokens_meta,
            apply_router_weight_on_input,
        )'''
    call='''        _epdiag_execute(plan=plan,scratch=raw[:kernel_bytes],hidden_states=hidden_states,
            prepared=prepared,topk_weights=local_weights,topk_ids=local_ids,output=output)'''
    if text.count(old)!=1 or text.count(final)!=1:raise RuntimeError('Exact EP apply anchors required')
    text=text.replace(old,new,1).replace(final,call,1)
    # Compiling a class preserves a real __class__ cell for the unchanged
    # non-EP super fallback. Reuse original class closure at the final binding.
    dummy='class _ApplyOwner:\n'+text
    ns={};exec(compile('from __future__ import annotations\n'+dummy,str(HERE/'adapter-apply-compiled.py'),'exec'),dict(original.__globals__),ns)
    code=ns['_ApplyOwner'].apply.__code__
    if code.co_freevars!=original.__code__.co_freevars:raise RuntimeError('Original EP apply closure drift')
    return FunctionType(code,dict(original.__globals__,_epdiag_execute=execute),original.__name__,original.__defaults__,original.__closure__)


def make_execute(impl):
    original=impl.b12x_moe_fp4;launch=impl._launch_dynamic
    if original.__closure__ or launch.__closure__:raise RuntimeError('Expected native nonclosure execution functions')
    if Path(inspect.getsourcefile(original)).resolve()!=Path(impl.__file__).resolve()or Path(inspect.getsourcefile(launch)).resolve()!=Path(impl.__file__).resolve():raise RuntimeError('Native execution origin required')
    def cleared_launch(**kwargs):
        if kwargs.get('deterministic_output')is not True or kwargs.get('dynamic_route_mode')!='grouped':raise RuntimeError('Only deterministic grouped native launch')
        route=kwargs['workspace'].route_output;need=kwargs['m']*kwargs['num_topk']*kwargs['k']
        import torch
        if route.dtype!=torch.bfloat16 or route.numel()<need or kwargs['k']!=4096 or kwargs['num_topk']!=6:raise RuntimeError('Complete BF16 route workspace contract')
        # Every invocation, before original native frontend/FC2; graph capture
        # records this clear, so nonlocal unwritten slots never survive replay.
        route.zero_()
        return launch(**kwargs)
    isolated=FunctionType(original.__code__,dict(original.__globals__,_launch_dynamic=cleared_launch),original.__name__,original.__defaults__)
    def execute(*,plan,scratch,hidden_states,prepared,topk_weights,topk_ids,output):
        from b12x.moe import fused_moe
        if not plan.launch_plan.deterministic_output or plan.launch_plan.implementation!='dynamic':raise RuntimeError('Exact deterministic dynamic execution')
        binding=fused_moe.bind(plan,scratch=scratch,a=hidden_states,experts=prepared,topk_weights=topk_weights,topk_ids=topk_ids,output=output,input_scales_static=True,unit_scale_contract=False)
        return isolated(binding=binding)
    return execute,cleared_launch


def install():
    global _STATE
    if _STATE is not None:raise RuntimeError('Fresh EP diagnostic install only')
    if os.environ.get('TASK4_EP_DIAG')!='1'or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Explicit GPU0123 EP diagnostic only')
    if any(k.startswith('TASK3_')for k in os.environ):raise RuntimeError('No legacy TASK3 environment in native EP diagnostic')
    verify()
    import sys
    if any(name in sys.modules for name in ('fusion_entry','task3_fusion_impl','task3_fp8_impl','task3_agrs_fp8_entry','packed_fp8_transport_research.fused.worker_bootstrap')):raise RuntimeError('Legacy EP dispatch modules already loaded')
    import torch
    from vllm.model_executor.layers.fused_moe import b12x as native
    from b12x.moe.fused_moe import _impl
    from b12x.moe.fused_moe._tuning import MoeDecodeConfig
    if _impl.b12x_moe_fp4.__globals__ is not vars(_impl)or _impl._launch_dynamic.__globals__ is not vars(_impl):raise RuntimeError('Original native execution globals required')
    if getattr(native.B12xExperts,'_task3_ep_research',False)or getattr(native.B12xExperts,'_epdiag',False):raise RuntimeError('Native B12x Experts required before isolated subclass')
    module=ModuleType('_epdiag_adapter_source');module.__file__=str(HERE/'adapter-source.txt')
    import sys
    if module.__name__ in sys.modules:raise RuntimeError('Fresh adapter module identity')
    sys.modules[module.__name__]=module
    exec(compile((HERE/'adapter-source.txt').read_text(),module.__file__,'exec'),module.__dict__)
    Base=module.Task3B12xEPExpertsV2
    execute,cleared=make_execute(_impl)
    class DeterministicEPExperts(Base):
        _epdiag=True
        def _plan(self,*,tokens,topk,activation,apply_router_weight_on_input=False):
            if not self.moe_config.moe_parallel_config.use_ep:raise RuntimeError('Diagnostic class is EP only')
            if apply_router_weight_on_input or int(topk)!=6 or self._quant_mode!='w4a8_mx':raise RuntimeError('Official outputweighted MXFP4topk6 only')
            n=max(int(tokens),1);key=('epdiag-native-grouped128-det-v1',n,int(topk),activation,False)
            if key in self._plans:return self._plans[key]
            if native._is_current_stream_capturing():raise RuntimeError('All EPdet plans must precede graph capture')
            prepared=self._prepared()
            if int(prepared.num_experts)!=64 or int(prepared.hidden_size)!=4096 or int(prepared.intermediate_size)!=2048:raise RuntimeError('Official E64 H4096 I2048 shard required')
            from b12x.moe import fused_moe
            limit,alpha,beta=self._swiglu_params(activation)
            # Explicit common groupedM128 route for every positive M; avoids
            # unsupported micro/direct tails without dropping legitimate rows.
            decode=MoeDecodeConfig(backend='dynamic',route_planner='internal',max_active_clusters=None,dynamic_tile_m=128,dynamic_route_mode='grouped')
            caps=fused_moe.Caps(max_tokens=n,num_topk=6,device=prepared.w1_fp4.device,weight_plan=prepared.plan,core_token_counts=(n,),route_num_experts=0,quant_mode=self._quant_mode,apply_router_weight_on_input=False,swiglu_limit=limit,swiglu_alpha=alpha,swiglu_beta=beta,deterministic_output=True,decode_config=decode,frozen=True)
            plan=fused_moe.plan(caps)
            if plan.launch_plan.implementation!='dynamic'or not plan.launch_plan.deterministic_output:raise RuntimeError('Native plan reduction differs')
            route_specs=[s for s in plan._core_workspace_plan.tensor_specs if s.name=='route_output']
            if len(route_specs)!=1 or tuple(route_specs[0].shape)!=(n*6,4096):raise RuntimeError('FullMtopk route workspace missing')
            self._plans[key]=plan
            return plan
        def warmup_launches(self,layer,*,token_counts):
            if torch.cuda.is_current_stream_capturing():raise RuntimeError('Warmup before capture')
            prepared=self._prepared();device=prepared.w1_fp4.device;count=0
            # Native EP prepare gathers up to4 times local scheduledrows.
            local={int(n)for n in token_counts if int(n)>0};counts=sorted(local|{4*n for n in local})
            for n in counts:
                plan=self._plan(tokens=n,topk=6,activation=layer.activation,apply_router_weight_on_input=False)
                a=torch.zeros((n,4096),device=device,dtype=torch.bfloat16);out=torch.empty_like(a)
                scratch=torch.empty((native._b12x_scratch_nbytes(plan),),device=device,dtype=torch.uint8)
                ids=torch.arange(6,device=device,dtype=torch.int32).unsqueeze(0).expand(n,-1).contiguous();weights=torch.full((n,6),1/6,device=device,dtype=torch.float32)
                for dtype in(torch.int32,torch.int64):execute(plan=plan,scratch=scratch,hidden_states=a,prepared=prepared,topk_weights=weights,topk_ids=ids.to(dtype),output=out);count+=1
            return count
    DeterministicEPExperts.apply=clone_apply(Base.apply,execute)
    native.B12xExperts=DeterministicEPExperts
    _STATE=dict(active=True,generation=os.environ['TASK4_LAUNCH_GENERATION'],policy='nativeEPv2/fullMtopkBF16route/perinvocationclear/nativefixedtopksum',
        grouped_tile_m=128,deterministic_output=True,legacy_dispatch=False,formal_eligible=False,provider=DeterministicEPExperts)
    return status()


def status():
    if _STATE is None:return dict(active=False)
    return {k:v for k,v in _STATE.items()if k!='provider'}

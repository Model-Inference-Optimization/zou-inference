"""Process-local native factory cap, armed only inside eager DBO expert region."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from hashlib import sha256
import inspect
from pathlib import Path
from types import FunctionType

ARM=ContextVar('task4_moe_frontend_cap',default=False)
IMPL_SHA='fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e'
DYNAMIC_SHA='335bce6271c66989a08ea3a00b023e5a07a6746a459e4bd715c4a068f5ac638a'
SILU_SHA='6fb88796c013a44fb660ea5cb41a4e086e7ca6a3dabaecfd804afeb698a5fe86'
_STATE=None


def digest(p):return sha256(Path(p).read_bytes()).hexdigest()
@contextmanager
def capped():
    token=ARM.set(True)
    try:yield
    finally:ARM.reset(token)


def install():
    global _STATE
    if _STATE is not None:raise RuntimeError('Fresh MoE frontend install only')
    from b12x.moe.fused_moe import _impl
    from b12x.moe._shared.kernels import dynamic,silu
    from .candidate import FrontendCap160Silu as Candidate
    for module,want in[(_impl,IMPL_SHA),(dynamic,DYNAMIC_SHA),(silu,SILU_SHA)]:
        if digest(module.__file__)!=want:raise RuntimeError('Native frontend ABI drift '+module.__file__)
    original=_impl._get_dynamic_kernel;spec0=_impl._get_activation_kernel_spec;compile0=_impl.b12x_compile
    if original.__closure__ or original.__globals__ is not vars(_impl):raise RuntimeError('Unmodified exact native dynamic factory required')
    source=digest(Path(__file__).with_name('candidate.py'))
    def spec(activation,*args,**kwargs):
        result=spec0(activation,*args,**kwargs)
        if result.activation!='silu'or result.dynamic_kernel_cls is not silu.MoEDynamicKernelSilu:raise RuntimeError('Native SiLU class required')
        return replace(result,dynamic_kernel_cls=Candidate)
    def compiler(func,*args,**kwargs):
        from b12x._lib.compiler import KernelCompileSpec
        kernel=getattr(func,'_kernel',None)
        if not isinstance(kernel,Candidate)or not kernel.external_materialized_fc1 or not kernel.external_materialized_fc2 or not kernel.deterministic_output:raise RuntimeError('Exact native deterministic split candidate required')
        key=kwargs.get('compile_spec')
        if key is None:raise RuntimeError('Native compile key required')
        kwargs['compile_spec']=KernelCompileSpec.from_key('task4.moestream.native_frontend160',1,(key.json_key,source))
        return compile0(func,*args,**kwargs)
    scope=dict(vars(_impl),_DYNAMIC_KERNEL_CACHE={},_get_activation_kernel_spec=spec,b12x_compile=compiler)
    candidate=FunctionType(original.__code__,scope,original.__name__,original.__defaults__);candidate.__kwdefaults__=original.__kwdefaults__
    sig=inspect.signature(original)
    def eligible(v):
        return (v['E'],v['k'],v['n'],v['num_topk'],v['quant_mode'],v['deterministic_output'],v['planned_tile_m'])==(64,4096,2048,6,'w4a8_mx',True,128)and 513<=v['m']<=34304
    def dispatch(*args,**kwargs):
        b=sig.bind(*args,**kwargs);b.apply_defaults();v=b.arguments
        if not ARM.get():
            result=original(*args,**kwargs)
            if eligible(v):
                import torch
                if not torch.cuda.is_current_stream_capturing():
                    # Parent's ordinary pre-model/graph warmup resolves both
                    # kernels without ever running the capped variant here.
                    candidate(*args,**kwargs);_STATE['prewarmed_calls']+=1
            return result
        if (v['E'],v['k'],v['n'],v['num_topk'],v['quant_mode'],v['deterministic_output'],v['planned_tile_m'])!=(64,4096,2048,6,'w4a8_mx',True,128):raise RuntimeError('Exact capped model geometry required')
        if v['m']<513:return original(*args,**kwargs)
        if v['m']>34304 or v['activation']!='silu'or not v['w4a8_repacked']or not v['share_input_across_experts']or v['direct_routing']or v['trellis_bits']or v['w4a8_n64_repacked']:raise RuntimeError('Exact grouped materialized native recipe only')
        if v['mac_override']not in(None,188):raise RuntimeError('Full native phase MAC188 required')
        compiled,mac=candidate(*args,**kwargs)
        if mac!=188:raise RuntimeError('Actual materialized phase MAC must remain188')
        _STATE['capped_calls']+=1
        return compiled,mac
    _impl._get_dynamic_kernel=dispatch
    _STATE=dict(active=True,capped_calls=0,prewarmed_calls=0,candidate_sha256=source,cap=160,phase_MAC=188,graph_original=True)
    return dict(_STATE)


def status():return dict(active=False)if _STATE is None else dict(_STATE)

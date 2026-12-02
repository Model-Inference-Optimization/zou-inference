"""Explicit standalone process-local cap factory; not a serving installer."""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from hashlib import sha256
import inspect
from pathlib import Path
from types import FunctionType

ARM=ContextVar('frontend_admission_arm',default='native188')
CALLS=[]
IMPL_SHA='fdd204b790df0e237f52f1c2a754cc4e0433b701a7aacc20d8a0896c34a7b49e'
DYNAMIC_SHA='335bce6271c66989a08ea3a00b023e5a07a6746a459e4bd715c4a068f5ac638a'
SILU_SHA='6fb88796c013a44fb660ea5cb41a4e086e7ca6a3dabaecfd804afeb698a5fe86'
STATE=None


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()


@contextmanager
def use(arm):
    if arm not in('native188','cap160'):raise ValueError('Known admission arm only')
    token=ARM.set(arm)
    try:yield
    finally:ARM.reset(token)


def install():
    global STATE
    if STATE is not None:raise RuntimeError('Fresh standalone process only')
    from b12x.moe.fused_moe import _impl
    from b12x.moe._shared.kernels import dynamic,silu
    from candidate import FrontendCap160Silu as Candidate
    for module,want in[(_impl,IMPL_SHA),(dynamic,DYNAMIC_SHA),(silu,SILU_SHA)]:
        if sha(module.__file__)!=want:raise RuntimeError('Native source drift '+module.__file__)
    original=_impl._get_dynamic_kernel
    if original.__closure__ or original.__globals__ is not vars(_impl):raise RuntimeError('Exact native nonclosure factory')
    original_spec=_impl._get_activation_kernel_spec
    original_compile=_impl.b12x_compile
    source_digest=sha(Path(__file__).with_name('candidate.py'))
    def spec(activation,*args,**kwargs):
        result=original_spec(activation,*args,**kwargs)
        if result.activation!='silu'or result.dynamic_kernel_cls is not silu.MoEDynamicKernelSilu:raise RuntimeError('Only native SiLU dynamic spec')
        return replace(result,dynamic_kernel_cls=Candidate)
    def compile_candidate(func,*args,**kwargs):
        from b12x._lib.compiler import KernelCompileSpec
        kernel=getattr(func,'_kernel',None)
        if not isinstance(kernel,Candidate):raise RuntimeError('Actual frontend candidate factory not selected')
        if not kernel.external_materialized_fc1 or not kernel.external_materialized_fc2 or not kernel.deterministic_output:raise RuntimeError('Deterministic split materialized FC1/FC2 required')
        key=kwargs.get('compile_spec')
        if key is None:raise RuntimeError('Exact native compile key required')
        kwargs['compile_spec']=KernelCompileSpec.from_key('task4.frontend_admission.cap160',1,(key.json_key,source_digest))
        return original_compile(func,*args,**kwargs)
    scope=dict(vars(_impl),_DYNAMIC_KERNEL_CACHE={},_get_activation_kernel_spec=spec,b12x_compile=compile_candidate)
    candidate=FunctionType(original.__code__,scope,original.__name__,original.__defaults__)
    candidate.__kwdefaults__=original.__kwdefaults__
    signature=inspect.signature(original)
    def dispatch(*args,**kwargs):
        bound=signature.bind(*args,**kwargs);bound.apply_defaults();b=bound.arguments
        if (b['E'],b['k'],b['n'],b['num_topk'],b['quant_mode'],b['deterministic_output'],b['planned_tile_m'])!=(64,4096,2048,6,'w4a8_mx',True,128):raise RuntimeError('Exact deterministic E64/H4096/I2048/topk6/M128 only')
        if b['activation']!='silu'or not b['w4a8_repacked']or b['trellis_bits']or b['w4a8_n64_repacked']:raise RuntimeError('No trellis/n64/other recipe')
        m=b['m'];planned=b['planned_num_tokens']
        if type(m)is not int or not 513<=m<=34304 or planned not in(None,m):raise RuntimeError('Exact observed large-M capacity only')
        if b['max_rows']!=((m*6+127)//128)*128:raise RuntimeError('Exact native M128 routed capacity only')
        if not b['share_input_across_experts']or b['direct_routing']:raise RuntimeError('Shared input grouped split required')
        if b['mac_override']not in(None,188):raise RuntimeError('Native full-grid max_active_clusters must be188')
        result=(candidate if ARM.get()=='cap160'else original)(*args,**kwargs)
        if result[1]!=188:raise RuntimeError('Actual materialized phase MAC must remain188')
        if len(CALLS)<64:CALLS.append(dict(arm=ARM.get(),m=m,max_rows=b['max_rows'],max_active_clusters=result[1]))
        return result
    launch=_impl._launch_dynamic
    def cleared(**kwargs):
        import torch
        if kwargs.get('deterministic_output')is not True or kwargs.get('dynamic_route_mode')!='grouped':raise RuntimeError('Native fixed route reduction only')
        route=kwargs['workspace'].route_output
        need=kwargs['m']*kwargs['num_topk']*kwargs['k']
        if route.dtype!=torch.bfloat16 or route.numel()<need:raise RuntimeError('Full route output workspace')
        route.zero_()
        return launch(**kwargs)
    # Explicit standalone process bindings only. Kernel math, source files,
    # native launch-flat ABI and torch custom-op registration remain intact.
    _impl._get_dynamic_kernel=dispatch;_impl._launch_dynamic=cleared
    STATE=dict(candidate_sha256=source_digest,native_impl_sha256=IMPL_SHA,native_dynamic_sha256=DYNAMIC_SHA,
        cap=160,materialized_phases_grid_unchanged=True,deterministic_route_clear=True,serving_install=False)
    return dict(STATE)

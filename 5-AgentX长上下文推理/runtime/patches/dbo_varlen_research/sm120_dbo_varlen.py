"""Explicit DBO+DSpark K3+EP4 SM120 worker profile, pinned to be47189f3.

Uses native V2 request slicing, per-microbatch metadata builders and target/draft
workspace lanes. Adds persistent 64-byte input staging and the reviewed local
varlen zero-query path. Import has no torch/vLLM side effects.
"""
from __future__ import annotations
import ast
import functools
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from typing import Any

PROFILE = "vllm-nightly-be47189f3-dbo2-dspark-k3-ep4-varlen"
MARKER = "TASK3_DBO2_K3_EP4_VARLEN_V1"
CORE_SHA256 = "abd4ed0bce2c31322b3f744a27bc95b6c610bcb4cf0aeb37affda5975ac7cedf"
QUACK_SHA256 = "9d708639188592d22ab1fc98370d66ebd9ebf08cba88b6673fcfb1d07b214321"
AGRS_SHA256 = "d3a2112ba91a99fe026fe83ccd1d8988c714043a12bf73d6bad5c969fa333e70"
EXPECTED_SOURCES = {'model_executor/layers/fused_moe/prepare_finalize/naive_dp_ep.py': '7c1b41fbfe1a78cab47be466cb152a450fec5e9557d47ad8172e2df8c3d81f8a',
 'model_executor/layers/indexer_topk.py': 'a40cb7da281c1e1690f97fa5edbe762f6d601b4ecd4e9562e1d105a6318f6587',
 'model_executor/layers/sparse_attn_indexer.py': 'a94f115e837a16fbaaeb67ea79157a55d49d50b7f54a0ed0048a556ad02af340',
 'models/deepseek_v4/nvidia/model.py': 'f711e9ae79e06bdf58e435a90d47bdd0e29d5833c829221bd0072118586d81c9',
 'models/deepseek_v4/nvidia/ops/sparse_attn_compress_cutedsl.py': 'cde5fb4bfbe59f67e2550f65c9ff6045df6fe524fb110d9a171659e5ee448336',
 'third_party/deep_gemm/_C.py': '17d10da82da55d9eab32902c4fbcba5dbac0cbb32c480f772ddc3585237e40d7',
 'third_party/deep_gemm/_C_extension.abi3.so': '78f743004a9cdb6e90e01ac8acd9586084f7491587a4ddec881e66e641167157',
 'third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh': 'bbf7f7fb397adaa54bcf16eff299cb340edc380b1f0fe0c2b5a23c604454804e',
 'third_party/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh': '6d11444e533a7adeaacc760eee73841df1198b260b1c71e28cdc0aa240636b89',
 'utils/deep_gemm.py': 'e1374206aa0f943a3ef3f69b6c7739e0872670624c386bb51eacd417fe7fef86',
 'v1/attention/backends/mla/indexer.py': '143db09911bc6761a8eed27a81c8b222b0a6aca348ebd292da15f37e459f93fe',
 'v1/attention/ops/metadata.py': '84c0d0f0d1a6147720caaa21a5da473656e6346731c94b469123639a165b645f',
 'v1/worker/gpu/attn_utils.py': '6dad71363ac7d0035eb67d7d66dc65bb0a9b9e44fedc845f05e9589d63797215',
 'v1/worker/gpu/cudagraph_utils.py': 'ff3e61e2a309cf900bd7b07e736614f64715b5de2608b2b558513e7916b3f548',
 'v1/worker/gpu/model_runner.py': '3d5b41570da45f995ab8f748bf5b650e1dc8599f7a453547d5bb8a0c3f26f004',
 'v1/worker/gpu/model_states/default.py': '8adc9d09f46c68ba8eecc465318bbe12b93324502f839e3e75b1e2f7fcb9d63c',
 'v1/worker/gpu/spec_decode/dspark/config.py': 'd19724e2e904d6f71bfb00fd64bd53797c553445801f6f5ff7f90fddc4a70500',
 'v1/worker/gpu/spec_decode/speculator.py': '4160aace85d4e3cba260bc4c4747d77470d37bb8d776064b567db9d12d6cb574',
 'v1/worker/gpu/ubatch_utils.py': '840dd480c54e18549bcc07e8b7efcf45092640c6457e44166abf9b53405c699b',
 'v1/worker/gpu_worker.py': 'df796198fbfc1576d6c8c647ba875b7f1bca3e70a9c5a09cbc45f733f84512e4',
 'v1/worker/ubatch_utils.py': 'ef5593a6cd2f18e70e47213b0d0b9a0ab084e98d5cfde4c39cc02a493f59851c',
 'v1/worker/utils.py': '0b25e1706b3eb8b9bb7c6f75431a2478ed0d9f92ac3b1843f7b46280c161165b',
 'v1/worker/worker_base.py': '66bd8acb2e022c2f916807db17d01bbadaad7973e1024e0597724eb20a7dc3b7',
 'v1/worker/workspace.py': '94f300f4999e7f1872f33cabeb22ccc1276323273d34b6771f0aa284c65c5233'}


def load_module(name,path,expected=None):
    if expected and sha256(path.read_bytes()).hexdigest()!=expected:
        raise RuntimeError(f"Reviewed dependency changed: {path.name}")
    if name in sys.modules:return sys.modules[name]
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module


def load_core():
    return load_module("task3_dbo_varlen_core",Path(__file__).resolve().parent.parent/
                       "indexer_research/sm120_varlen_overlay_core.py",CORE_SHA256)


def eligible_config(config:Any)->bool:
    p=getattr(config,"parallel_config",None)
    model=getattr(config,"model_config",None)
    spec=getattr(config,"speculative_config",None)
    attention=getattr(config,"attention_config",None)
    kernel=getattr(config,"kernel_config",None)
    compilation=getattr(config,"compilation_config",None)
    if any(x is None for x in (p,model,spec,attention,kernel,compilation)):return False
    hf=getattr(model,"hf_text_config",None) or getattr(model,"hf_config",None)
    resolver=getattr(attention,"resolve_indexer_kv_dtype",None)
    dtype=resolver("fp8") if callable(resolver) else getattr(attention,"indexer_kv_dtype",None)
    mode=getattr(compilation,"cudagraph_mode",None)
    mode=getattr(mode,"name",str(mode)).upper()
    return (
        "DeepseekV4ForCausalLM" in (getattr(hf,"architectures",()) or ())
        and getattr(hf,"index_head_dim",None)==128
        and getattr(hf,"index_n_heads",None)==64
        and getattr(hf,"index_topk",None)==512
        and getattr(p,"tensor_parallel_size",None)==1
        and getattr(p,"data_parallel_size",None)==4
        and getattr(p,"pipeline_parallel_size",None)==1
        and getattr(p,"enable_expert_parallel",None) is True
        and getattr(p,"enable_dbo",None) is True
        and getattr(p,"num_ubatches",None)==2
        and getattr(p,"all2all_backend",None)=="allgather_reducescatter"
        and not getattr(p,"enable_eplb",False)
        and getattr(p,"decode_context_parallel_size",None)==1
        and getattr(p,"prefill_context_parallel_size",None)==1
        and getattr(kernel,"moe_backend",None)=="b12x"
        and dtype=="fp8"
        and getattr(spec,"method",None)=="dspark"
        and getattr(spec,"num_speculative_tokens",None)==3
        and not getattr(spec,"enable_adaptive_verification",False)
        and not getattr(spec,"num_speculative_tokens_per_batch_size",None)
        and not getattr(spec,"prefill_context_kv_only",False)
        and getattr(config,"lora_config",None) is None
        and mode in ("NONE","FULL","FULL_DECODE_ONLY","FULL_AND_PIECEWISE")
    )


def source_boundary_evidence(root,config):
    tree=ast.parse((root/"models/deepseek_v4/nvidia/model.py").read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_use_sequence_parallel")
    ns={"VllmConfig":Any,"MEGA_MOE_BACKENDS":set()}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),"<audited-sequence-parallel>","exec"),ns)
    if ns["_use_sequence_parallel"](config):raise RuntimeError("Indexer queries must stay rank-local")
    return {
        "query_ownership":"rank-local; qsl rebased and block tables sliced by native UBatchRunner",
        "split_policy":"native request-boundary split for uniform K3; native token split for mixed prefill",
        "metadata":"distinct indexer builder and persistent arrays per microbatch, checked at UBatchRunner init",
        "draft_metadata":"native Speculator disables reuse of target microbatch metadata",
        "workspace":"native 2 microbatch slots x 2 target/draft lanes",
        "output":"native recursive merge preserves main and auxiliary DSpark hidden states",
        "input_alignment":"64-byte persistent positions/slot mappings copied once per microbatch",
        "capture_transport":"same-stream AgRs fallback; eager compute/communication overlap",
    }


def make_build_wrapper(original,patched,platform_enabled):
    @functools.wraps(original)
    def build(self,*args,**kwargs):
        if platform_enabled() and eligible_config(self.vllm_config):return patched(self,*args,**kwargs)
        return original(self,*args,**kwargs)
    build._task3_sm120_varlen_overlay=MARKER
    return build


def install(config=None):
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group,get_dp_group,get_ep_group
    from vllm.model_executor.layers.fused_moe import b12x
    from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.worker.workspace import current_workspace_manager
    config=get_current_vllm_config() if config is None else config
    if not eligible_config(config):
        raise RuntimeError("DBO varlen requires fixed DSpark K3, B12X TP1 DP4 EP4 PP1 AgRs, DBO2, FP8 indexer; no adaptive/LoRA/CP/PIECEWISE-only")
    if not getattr(b12x.B12xExperts,"_task3_ep_research_v2",False):
        raise RuntimeError("Install qualified B12X EP v2 before this worker profile")
    agrs=Path(__file__).resolve().parent.parent/"agrs_async_nightly/agrs_async_nightly.py"
    prepare=naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular.prepare_async
    if sha256(agrs.read_bytes()).hexdigest()!=AGRS_SHA256 or Path(prepare.__code__.co_filename).resolve()!=agrs:
        raise RuntimeError("Install verified nightly asynchronous AgRs bootstrap before config/worker creation")
    sizes={name:int(group.world_size) for name,group in (("tp",get_tp_group()),("dp",get_dp_group()),("ep",get_ep_group()))}
    if sizes!={"tp":1,"dp":4,"ep":4} or get_dp_group().rank_in_group!=get_ep_group().rank_in_group:
        raise RuntimeError(f"Unqualified runtime groups: {sizes}")
    workspace=current_workspace_manager()
    if workspace._num_ubatches!=2 or workspace._num_lanes<2:
        raise RuntimeError("DBO+DSpark requires 2 microbatch slots and separate draft workspace lane")
    root=Path(vllm.__file__).resolve().parent
    core=load_core()
    hashes=core.verify_sources(root,EXPECTED_SOURCES)
    quack_path=root.parent/"quack/compile_utils.py"
    if sha256(quack_path.read_bytes()).hexdigest()!=QUACK_SHA256:
        raise RuntimeError("CuTe tensor alignment helper changed; re-review")
    boundary=source_boundary_evidence(root,config)
    def platform_enabled():
        p=indexer.current_platform
        return p.is_cuda() and p.is_device_capability_family(120) and indexer.has_deep_gemm()
    if not platform_enabled() or indexer._supports_native_decode(4):
        raise RuntimeError("Expected reviewed SM120 flattened K3 next_n=1 path")
    previous=getattr(indexer,"_task3_sm120_varlen_overlay_state",None)
    if previous is not None:
        if previous["profile"]!=PROFILE:raise RuntimeError("Another varlen profile is active; use a fresh worker")
        return {**previous,"already_installed":True}
    cls=getattr(indexer,core.BUILDER)
    original_build,original_support=cls.build,indexer._supports_varlen_paged_mqa_logits
    source_path=root/core.INDEXER
    for function in (original_build,original_support):
        if hasattr(function,"__wrapped__") or Path(function.__code__.co_filename).resolve()!=source_path:
            raise RuntimeError("Existing indexer wrapper requires reviewed composition")
    patched=core.compile_patched_build(source_path.read_text(),original_build,str(source_path)+":task3-dbo")
    wrapped=make_build_wrapper(original_build,patched,platform_enabled)
    @functools.wraps(original_support)
    def supports_varlen():
        if original_support():return True
        if not platform_enabled():return False
        try:current=get_current_vllm_config()
        except (AssertionError,RuntimeError):return False
        return eligible_config(current)
    supports_varlen._task3_sm120_varlen_overlay=MARKER
    alignment=load_module("task3_nightly_dbo_aligned_inputs",Path(__file__).with_name("aligned_inputs.py"))
    aligned=alignment.install()
    cls.build=wrapped
    indexer._supports_varlen_paged_mqa_logits=supports_varlen
    state={"installed":True,"already_installed":False,"profile":PROFILE,
           "configuration":"DBO2 B12X EP4 DP4 TP1 fixed DSpark K3",
           "source_hashes":hashes,"runtime_groups":sizes,"source_boundary":boundary,
           "alignment":aligned,"gpu_complete_model_validated":False,"formal_score_validated":False}
    indexer._task3_sm120_varlen_overlay_state=state
    return state


class Task3DBOVarlenWorkerExtension:
    def init_worker_extension(self):
        core=load_core()
        lifecycle=core.validate_worker_hook(self)
        if type(self.model_runner).__module__!="vllm.v1.worker.gpu.model_runner":
            raise RuntimeError("DBO varlen is pinned to the V2 GPUModelRunner")
        result=install(self.vllm_config)
        from vllm.logger import init_logger
        init_logger(__name__).info("task3 DBO+K3+EP4 varlen: %s",{**result,"worker_hook":lifecycle})

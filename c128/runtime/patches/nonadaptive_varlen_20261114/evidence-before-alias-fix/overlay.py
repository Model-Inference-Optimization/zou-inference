"""Process-local nonadaptive variable-query FULL graphs for task3 be47189f3.
Import is inert. Install only in a fresh initialized worker before model load.
"""
from __future__ import annotations
import ast
import functools
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = Path("/home/zoujiarui/aiinfra/task3")
PROFILE = "task3-nonadaptive-varlen-target-v1"
_STATE = None
_MANAGERS = []
INDEXER = "v1/attention/backends/mla/indexer.py"
RUNNER = "v1/worker/gpu/model_runner.py"
GRAPH = "v1/worker/gpu/cudagraph_utils.py"
BOUND_OLD = "            if self.use_adaptive_verification:\n"
BOUND_NEW = "            if self.use_adaptive_verification or self.supports_varlen:\n"
INPUT_OLD = """            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else None
            ),"""
INPUT_NEW = """            max_query_len=(
                int(num_scheduled_tokens_upper_bound.max())
                if adaptive_verification is not None
                else batch_desc.max_query_len
            ),"""

def eligible(config):
    m,p,s,a,k,sch = [getattr(config,x,None) for x in (
        "model_config","parallel_config","speculative_config",
        "attention_config","kernel_config","scheduler_config")]
    if any(x is None for x in (m,p,s,a,k,sch)): return False
    hf = getattr(m,"hf_text_config",None) or getattr(m,"hf_config",None)
    return (
        "DeepseekV4ForCausalLM" in (getattr(hf,"architectures",()) or ())
        and (getattr(hf,"index_head_dim",None),getattr(hf,"index_n_heads",None),
             getattr(hf,"index_topk",None)) == (128,64,512)
        and m.max_model_len == 132099
        and (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)
        and p.enable_expert_parallel is True
        and p.enable_dbo is True
        and p.all2all_backend == "allgather_reducescatter"
        and not getattr(p,"enable_eplb",False)
        and not getattr(p,"enable_fault_tolerance",False)
        and (p.decode_context_parallel_size,p.prefill_context_parallel_size)==(1,1)
        and (p.dbo_decode_token_threshold,p.dbo_prefill_token_threshold)==(256,256)
        and k.moe_backend == "b12x"
        and a.resolve_indexer_kv_dtype("fp8") == "fp8"
        and (s.method,s.num_speculative_tokens)==("dspark",3)
        and not s.enable_adaptive_verification
        and not getattr(s,"prefill_context_kv_only",False)
        and (sch.max_num_seqs,sch.max_num_batched_tokens)==(32,8192)
        and getattr(config,"lora_config",None) is None)

def verify_sources(root):
    pins=json.loads((HERE/"source-pins.json").read_text())
    actual={}
    for relative,digest in pins.items():
        path=TASK/relative if relative.startswith("runtime/patches/") else root/relative
        got=hashlib.sha256(path.read_bytes()).hexdigest()
        if got!=digest: raise RuntimeError("Unreviewed source drift: "+relative)
        actual[relative]=got
    return actual

def load_core():
    p=TASK/"runtime/patches/indexer_research/sm120_varlen_overlay_core.py"
    spec=importlib.util.spec_from_file_location("_task3_nonadaptive_varlen_core",p)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def compile_build(core, source, original, filename):
    if source.count(BOUND_OLD)!=1:
        raise RuntimeError("Expected one adaptive-only scatter-bound branch")
    # The same device metadata may replay a different query distribution.
    # Keep scatter width K+1 and select the per-request varlen writer even
    # though native adaptive verification and budget selection remain OFF.
    source=source.replace(BOUND_OLD,BOUND_NEW,1)
    return core.compile_patched_build(source,original,filename)

def compile_inputs(source, original, filename):
    import __future__, textwrap
    tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="GPUModelRunner")
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="prepare_inputs")
    extracted="\n".join(source.splitlines()[node.lineno-1:node.end_lineno])+"\n"
    if extracted.count(INPUT_OLD)!=1 or original.__closure__:
        raise RuntimeError("Runner input-bound source changed")
    replacement=textwrap.dedent(extracted.replace(INPUT_OLD,INPUT_NEW,1))
    ns={}
    exec(compile(replacement,filename,"exec",flags=__future__.annotations.compiler_flag,
                 dont_inherit=True),original.__globals__,ns)
    return functools.update_wrapper(ns["prepare_inputs"],original)

def make_manager_init(original):
    @functools.wraps(original)
    def init(self,vllm_config,device,cudagraph_mode,decode_query_lens,
             lora_capture_cases=None,varlen_decode=False,ubatch_runner=None):
        if not eligible(vllm_config):
            raise RuntimeError("Nonadaptive varlen target configuration changed")
        if max(decode_query_lens)!=4 or varlen_decode:
            raise RuntimeError("Expected nonadaptive target K3 graph manager")
        result=original(self,vllm_config,device,cudagraph_mode,decode_query_lens,
                        lora_capture_cases=lora_capture_cases,varlen_decode=True,
                        ubatch_runner=ubatch_runner)
        self._task3_nonadaptive_varlen=PROFILE
        _MANAGERS.append(self)
        return result
    return init

def install(worker):
    global _STATE
    if _STATE is not None: raise RuntimeError("Fresh worker required; no hot switch")
    import vllm
    from vllm.config import get_current_vllm_config
    from vllm.distributed import get_tp_group,get_dp_group,get_ep_group
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.worker.gpu import cudagraph_utils as cg, model_runner as mr
    from vllm.v1.worker.gpu.attn_utils import get_varlen_cudagraph_unsupported_backend
    from vllm.model_executor.layers.fused_moe import b12x
    from dbo_varlen_research import zero_query_nightly
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse
    config=worker.vllm_config
    root=Path(vllm.__file__).resolve().parent
    hashes=verify_sources(root)
    core=load_core()
    lifecycle=core.validate_worker_hook(worker)
    if not eligible(config): raise RuntimeError("Expected TP1 DP4 EP4 DBO K3 nonadaptive pinned profile")
    if worker.model_runner.adaptive_verification is not None:
        raise RuntimeError("Native adaptive state must remain absent")
    if not getattr(b12x.B12xExperts,"_task3_ep_research_v2",False):
        raise RuntimeError("Task3 B12X EP v2 must be installed first")
    if flashinfer_sparse.DeepseekV4FlashInferSM120Attention._forward_sparse_impl is not zero_query_nightly.forward_sparse_nonempty:
        raise RuntimeError("Reviewed zero-query sparse correction must be installed first")
    tp,dp,ep=get_tp_group(),get_dp_group(),get_ep_group()
    if (tp.world_size,dp.world_size,ep.world_size)!=(1,4,4) or ep.rank_in_group!=dp.rank_in_group:
        raise RuntimeError("EP expert ownership must align with rank-local DP attention")
    def platform_ok():
        p=indexer.current_platform
        return p.is_cuda() and p.is_device_capability_family(120) and indexer.has_deep_gemm()
    if not platform_ok() or indexer._supports_native_decode(4):
        raise RuntimeError("Expected SM120 flattened next_n=1 kernel")
    if getattr(indexer,"_task3_sm120_varlen_overlay_state",None) is not None:
        raise RuntimeError("Another indexer profile is already active")
    cls=indexer.DeepseekV32IndexerMetadataBuilder
    originals=[(cls.build,INDEXER),(indexer._supports_varlen_paged_mqa_logits,INDEXER),
               (cg.ModelCudaGraphManager.__init__,GRAPH),
               (cg.ModelCudaGraphManager.capture,GRAPH),(mr.GPUModelRunner.prepare_inputs,RUNNER)]
    for fn,relative in originals:
        if hasattr(fn,"__wrapped__") or Path(fn.__code__.co_filename).resolve()!=root/relative:
            raise RuntimeError("Unexpected runtime wrapper: "+fn.__qualname__)
    original_build=cls.build
    original_capability=indexer._supports_varlen_paged_mqa_logits
    patched_build=compile_build(core,(root/INDEXER).read_text(),original_build,str(HERE/"overlay.py")+":build")
    patched_inputs=compile_inputs((root/RUNNER).read_text(),mr.GPUModelRunner.prepare_inputs,str(HERE/"overlay.py")+":inputs")
    patched_init=make_manager_init(cg.ModelCudaGraphManager.__init__)
    capture_original=cg.ModelCudaGraphManager.capture
    capture_signature=inspect.signature(capture_original)
    @functools.wraps(capture_original)
    def capture(self,*args,**kwargs):
        bound=capture_signature.bind(self,*args,**kwargs)
        unsupported=get_varlen_cudagraph_unsupported_backend(
            bound.arguments["attn_groups"],self.vllm_config,4)
        if unsupported:
            raise RuntimeError("Backend does not support real varlen FULL replay: "+repr(unsupported))
        return capture_original(self,*args,**kwargs)
    @functools.wraps(original_capability)
    def capability():
        if original_capability():return True
        if not platform_ok():return False
        try:return eligible(get_current_vllm_config())
        except (AssertionError,RuntimeError):return False
    @functools.wraps(original_build)
    def build(self,*args,**kwargs):
        if eligible(self.vllm_config) and platform_ok():
            return patched_build(self,*args,**kwargs)
        return original_build(self,*args,**kwargs)
    # All replacements are prepared and validated before modifying live classes.
    cls.build=build
    indexer._supports_varlen_paged_mqa_logits=capability
    cg.ModelCudaGraphManager.__init__=patched_init
    cg.ModelCudaGraphManager.capture=capture
    mr.GPUModelRunner.prepare_inputs=patched_inputs
    _STATE={"installed":True,"profile":PROFILE,"source_hashes":hashes,
            "lifecycle":lifecycle,"dp_rank":dp.rank_in_group,
            "target":"native token-keyed FULL graph grid up to 128, query bound 4",
            "indexer":"device-QSL metadata, persistent zero-query dummy, bounded varlen scatter",
            "draft":"native DSpark fixed K3 DFlash graphs, unchanged",
            "native_adaptive":False,"DBO":"native thresholds 256/256; decode remains whole",
            "GPU_qualified":False,"performance_validated":False}
    indexer._task3_sm120_varlen_overlay_state=_STATE
    return status()

def status():
    return {"configuration":_STATE,"managers":[
        {"class":type(m).__name__,"varlen_decode":m.varlen_decode,
         "captured":m._graphs_captured,
         "descriptors":[{"mode":d.cg_mode.name,"tokens":d.num_tokens,
                         "requests":d.num_reqs,"uniform":d.uniform_token_count,
                         "max_query_len":d.max_query_len,"ubatches":d.num_ubatches}
                        for ds in m._capture_descs.values() for d in ds]}
        for m in _MANAGERS]}

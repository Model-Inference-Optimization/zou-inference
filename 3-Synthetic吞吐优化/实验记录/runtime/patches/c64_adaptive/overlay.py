"""Native DSpark adaptive verification + reviewed SM120 variable-Q metadata.

No confidence/sampling/rejection algorithm replacement. Real draft budgets,
GPU prefix allocation, compact target inputs and rollback remain native.
"""
from collections import Counter
from dataclasses import replace
from functools import wraps
from pathlib import Path
import hashlib,json
P=Path(__file__).resolve().parent
_STATE=None
COUNTERS=Counter()
LAST={}


def eligible(v):
    p=v.parallel_config;s=v.speculative_config;sch=v.scheduler_config
    hf=getattr(v.model_config,'hf_text_config',None) or v.model_config.hf_config
    return (s is not None and s.method=='dspark' and s.num_speculative_tokens==4
        and s.enable_adaptive_verification and not getattr(s,'prefill_context_kv_only',False)
        and getattr(hf,'model_type',None)=='deepseek_v4'
        and (p.tensor_parallel_size,p.data_parallel_size,p.pipeline_parallel_size)==(1,4,1)
        and p.enable_expert_parallel and p.enable_dbo and p.num_ubatches==2
        and (p.decode_context_parallel_size,p.prefill_context_parallel_size)==(1,1)
        and p.all2all_backend=='allgather_reducescatter'
        and p.dbo_decode_token_threshold==256 and p.dbo_prefill_token_threshold==256
        and (sch.max_num_seqs,sch.max_num_batched_tokens)==(32,8576)
        and v.kernel_config.moe_backend=='b12x'
        and v.compilation_config.cudagraph_mode.name=='FULL_DECODE_ONLY')


def exact_eager_boundaries(batch,starts):
    """Separate CPU validation, after explicit sync by the native DBO caller.

    Nativeadaptive CPU per-request counts are placeholders; only their sum
    is exact. NativeDBO slices must instead use the actualdeviceQSL mirror.
    """
    import numpy as np
    n=batch.num_reqs;values=np.asarray(starts)
    if (values.ndim!=1 or values.dtype.kind not in 'iu' or len(values)<n+1
        or values[0]!=0 or values[n]!=batch.num_tokens
        or not np.all(values[n:]==batch.num_tokens) or np.any(np.diff(values[:n+1])<=0)):
        raise RuntimeError('Adaptive actual CPU boundary mirror invalid')
    return replace(batch,query_start_loc_np=values.copy(),num_scheduled_tokens=np.diff(values)[:n].astype(np.int32))


def source_pins(root):
    pins=json.loads((P/'source-pins.json').read_text())
    for name,digest in pins.items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Adaptive source changed: '+name)
    return pins


def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('Fresh adaptive worker required')
    v=worker.vllm_config
    if not eligible(v):raise RuntimeError('Exact DP4EP4 nativeadaptive K4 profile required')
    if getattr(worker.model_runner,'model',None) is not None:raise RuntimeError('Before model load only')
    import vllm,torch
    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla import indexer
    from vllm.v1.worker.gpu import ubatch_utils as ub,model_runner as mr
    from vllm.v1.worker.gpu.spec_decode import adaptive_verification as av
    from indexer_research import sm120_varlen_overlay_core as core
    root=Path(vllm.__file__).resolve().parent;pins=source_pins(root)
    core.validate_worker_hook(worker)
    def platform():return indexer.current_platform.is_cuda() and indexer.current_platform.is_device_capability_family(120) and indexer.has_deep_gemm()
    if not platform():raise RuntimeError('SM120+DeepGEMM required')
    cls=indexer.DeepseekV32IndexerMetadataBuilder
    original_build=cls.build;original_capability=indexer._supports_varlen_paged_mqa_logits
    for fn in (original_build,original_capability):
        if hasattr(fn,'__wrapped__') or Path(fn.__code__.co_filename).resolve()!=root/'v1/attention/backends/mla/indexer.py':
            raise RuntimeError('Do not stack nonadaptive/unknown indexer overlays')
    # Pinnedcurrent native build ALREADY has adaptive max_decode_len=next_n,
    # write_is_uniform=False. Reuse just the reviewed zero-decode dummy fix;
    # stale adaptive_sm120 AST transforms/fingerprints are never loaded.
    patched=core.compile_patched_build((root/'v1/attention/backends/mla/indexer.py').read_text(),original_build,str(P/'overlay.py')+':build')
    @wraps(original_capability)
    def capability():
        if original_capability():return True
        if not platform():return False
        try:return eligible(get_current_vllm_config())
        except (AssertionError,RuntimeError):return False
    @wraps(original_build)
    def build(self,*args,**kwargs):
        if eligible(self.vllm_config) and platform():return patched(self,*args,**kwargs)
        return original_build(self,*args,**kwargs)
    # Indexer backend's native mismatch predicate itself consults the varlen
    # capability, so no dishonest ALWAYS/capability override is needed.
    original_prepare=ub.UBatchRunner.prepare
    @wraps(original_prepare)
    def prepare(self,batch,block_tables,slot_mappings,batch_desc,dp_sync_state=None,for_capture=False):
        if eligible(self.vllm_config) and not for_capture:
            # Realadaptive decode<=160 < boththresholds256, so split graphs
            # cannot be selected. DBO is reserved for genuine mixed/eager work.
            if batch_desc.cg_mode.name!='NONE':raise RuntimeError('Adaptive decode DBO graph is outside qualified profile')
            from vllm.utils.gpu_sync_debug import gpu_sync_allowed
            with gpu_sync_allowed():starts=batch.query_start_loc.detach().cpu().numpy().copy()
            batch=exact_eager_boundaries(batch,starts)
            COUNTERS['eager_DBO_exact_boundary_copies']+=1
        return original_prepare(self,batch,block_tables,slot_mappings,batch_desc,dp_sync_state,for_capture)
    original_budget=av.AdaptiveVerificationManager.get_num_tokens
    @wraps(original_budget)
    def budget(self,scheduled,drafts):
        result=original_budget(self,scheduled,drafts)
        count=sum(scheduled.values());COUNTERS['budget_calls']+=1
        COUNTERS['scheduled_rows_before_budget']+=count;COUNTERS['actual_target_rows_after_budget']+=result
        COUNTERS['saved_target_rows_before_DP_padding']+=count-result
        if result<count:COUNTERS['trimmed_batches']+=1
        LAST['budget']=dict(requests=len(scheduled),scheduled_rows=count,selected_rows=result,draft_budget=self._batch_budget[2])
        return result
    original_inputs=mr.GPUModelRunner.prepare_inputs
    @wraps(original_inputs)
    def inputs(self,*args,**kwargs):
        batch=original_inputs(self,*args,**kwargs)
        if eligible(self.vllm_config):
            COUNTERS['input_batches']+=1;COUNTERS['input_real_rows']+=batch.num_tokens
            COUNTERS['input_DP_graph_padded_rows']+=batch.num_tokens_after_padding
            LAST['inputs']=dict(requests=batch.num_reqs,real_rows=batch.num_tokens,padded_rows=batch.num_tokens_after_padding,
                                drafts=batch.num_draft_tokens,has_prefill=batch.has_prefill)
        return batch
    # All preparation above is CPU/source validation before live replacements.
    cls.build=build;indexer._supports_varlen_paged_mqa_logits=capability
    ub.UBatchRunner.prepare=prepare
    av.AdaptiveVerificationManager.get_num_tokens=budget;mr.GPUModelRunner.prepare_inputs=inputs
    _STATE=dict(installed=True,native_adaptive_algorithm=True,indexer='native adaptive bounds + existingSM120varlen + zeroquerydummy',
                DBO='decode wholeFULL; mixedprefill eager exact CPUboundary sync',source_pins=pins,
                full_model_quality_established=False,GPU_qualified=False)
    return status()


def status():return dict(configuration=_STATE,counters=dict(COUNTERS),last=dict(LAST))

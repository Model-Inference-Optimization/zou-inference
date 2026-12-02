"""Explicit PP4 async native/16-decode variants; never monkeypatch vLLM."""
from __future__ import annotations
import os
from pathlib import Path
from .source import verify_sources,compile_schedule,is_complete_decode,Summary
verify_sources()
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
_CAP_SCHEDULE=compile_schedule(Scheduler.schedule)
ROOT=Path(__file__).resolve().parents[3]

class _ScopedPP4(AsyncScheduler):
 _pp_decode_cap=None
 def __init__(self,*args,**kwargs):
  super().__init__(*args,**kwargs)
  c=self.vllm_config;p=c.parallel_config;s=c.scheduler_config;sp=c.speculative_config;m=c.model_config
  if not ((p.pipeline_parallel_size,p.tensor_parallel_size,p.data_parallel_size)==(4,1,1)
      and not p.enable_expert_parallel and not p.use_ubatching and s.async_scheduling
      and s.max_num_seqs==64 and s.max_num_active_seqs in (None,64)
      and s.max_num_batched_tokens==8576 and self.max_num_scheduled_tokens==8576
      and sp is not None and sp.method=='dspark' and sp.num_speculative_tokens==4
      and not sp.enable_adaptive_verification and c.lora_config is None
      and m.hf_text_config.model_type=='deepseek_v4' and m.max_model_len==327680
      and self.decode_stagger==4 and c.max_concurrent_batches==5
      and os.environ.get('CUDA_VISIBLE_DEVICES')=='0,1,2,3'
      and os.environ.get('TASK4_RUNTIME')=='0'
      and not any(k.startswith('TASK3_') for k in os.environ)):
   raise ValueError('c64_pp_stagger requires exact PP4TP1DP1/K4/async/8576/64 configuration')
  run='pp4-k4-stagger-002' if self._pp_decode_cap else 'pp4-k4-observe-001'
  if os.environ.get('C64_PP_RUN')!=run:raise ValueError('Explicit run identity mismatch')
  self._pp_summary=Summary(self._pp_decode_cap,ROOT/'results'/run/'scheduler-summary.json')
  if self._pp_summary.path.exists():raise FileExistsError(self._pp_summary.path)
  self._pp_summary.flush()
 @staticmethod
 def _pp_is_complete_decode(request,n):return is_complete_decode(request,n)
 def schedule(self,*args,**kwargs):
  before={rid:(r.is_prefill_chunk or r.num_computed_tokens<r.num_prompt_tokens) for rid,r in self.requests.items()}
  out=(_CAP_SCHEDULE(self,*args,**kwargs) if self._pp_decode_cap else super().schedule(*args,**kwargs))
  self._pp_summary.record(self,before,out)
  return out

class ObservedAsyncScheduler(_ScopedPP4):
 """Unmodified native schedule plus bounded request-count-only evidence."""

class StaggeredAsyncScheduler(_ScopedPP4):
 """At most16 complete decode queries per step; native prefill budget/cadence."""
 _pp_decode_cap=16

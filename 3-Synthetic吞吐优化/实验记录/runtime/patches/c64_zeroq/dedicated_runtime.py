from pathlib import Path
import hashlib,functools
P=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/models/deepseek_v4/nvidia/dspark.py')
SHA='84b575309b606640b972c5f0a9aec0c47d98fb6f57924e01a3f24eb591b3c3e3'
COUNTERS={"fp8_calls":0,"bf16_calls":0,"packed_calls":0,"fallback":0}
_INSTALLED=False
def install():
 global _INSTALLED
 if _INSTALLED:return dict(installed=True,counters=dict(COUNTERS))
 assert hashlib.sha256(P.read_bytes()).hexdigest()==SHA,'source drift'
 import torch
 from vllm.models.deepseek_v4.nvidia import dspark
 from .dedicated import insert as candidate
 native=dspark._insert_context_kv
 assert native.__module__==dspark.__name__,'already wrapped'
 @functools.wraps(native)
 def zeroq(attn,kv,positions,slot_mapping):
  dtype=attn.swa_cache_layer.kv_cache.dtype
  if dtype in (torch.float8_e4m3fn,torch.bfloat16,torch.uint8) and kv.ndim==2 and kv.shape[1]==512 and kv.dtype==torch.bfloat16 and kv.is_contiguous() and attn.head_dim==512 and attn.n_local_heads==64:
   COUNTERS['fp8_calls' if dtype==torch.float8_e4m3fn else 'packed_calls' if dtype==torch.uint8 else 'bf16_calls']+=1
   return candidate(attn,kv,positions,slot_mapping)
  COUNTERS['fallback']+=1
  return native(attn,kv,positions,slot_mapping)
 dspark._insert_context_kv=zeroq;_INSTALLED=True
 return dict(installed=True,source_sha=SHA,counters=dict(COUNTERS))
def status():return dict(installed=_INSTALLED,counters=dict(COUNTERS))

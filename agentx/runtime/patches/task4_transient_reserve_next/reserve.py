"""Explicit extra transient headroom before final extensible KV sizing."""
import hashlib,importlib,os,pathlib
EXTRA_BYTES=2*1024**3
PINS={
 "vllm.v1.worker.gpu_worker":"df796198fbfc1576d6c8c647ba875b7f1bca3e70a9c5a09cbc45f733f84512e4",
 "vllm.v1.worker.extensible_kv_cache":"ff64318b5f9af8824bb7444d438f835f3b9126ee6d67cc9c1e8824fb9d2604ab"}
_STATE=None
def install():
 global _STATE
 if os.environ.get("TASK4_TRANSIENT_RESERVE_GIB")!="2":raise RuntimeError("Explicit two GiB reserve required")
 modules=[importlib.import_module(x)for x in PINS]
 if _STATE is not None:
  if any(m.measure_kv_cache_blocks is not _STATE["patched"] for m in modules):raise RuntimeError("Reserve reference drift")
  return status()
 for m in modules:
  if hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest()!=PINS[m.__name__]:raise RuntimeError("Reserve source drift: "+m.__name__)
 original=modules[0].measure_kv_cache_blocks
 if modules[1].measure_kv_cache_blocks is not original:raise RuntimeError("Expected shared original final KV sizer")
 # Same supported process/model/cache regime as cap128, validated without CUDA calls.
 from task4_indexer_cap128_next.indexer_call_cap import _validate_contract
 _validate_contract()
 calls=[]
 def patched(kv_cache,vllm_config,device,*,init_free_memory,requested_memory):
  if not vllm_config.cache_config.enable_extensible_kv_cache:raise RuntimeError("Extra reserve needs extensible KV")
  if hasattr(kv_cache,"_task4_reserved_base_bytes"):
   base=kv_cache._task4_reserved_base_bytes
   if kv_cache.reserved_headroom_bytes!=base+EXTRA_BYTES:raise RuntimeError("Reserved headroom changed after override")
  else:
   base=int(kv_cache.reserved_headroom_bytes)
   if base<0:raise RuntimeError("Negative parent transient reserve")
   kv_cache._task4_reserved_base_bytes=base
   kv_cache.reserved_headroom_bytes=base+EXTRA_BYTES
  blocks=original(kv_cache,vllm_config,device,init_free_memory=init_free_memory,requested_memory=requested_memory)
  calls.append(dict(parent_reserve_bytes=base,extra_reserve_bytes=EXTRA_BYTES,effective_reserve_bytes=kv_cache.reserved_headroom_bytes,
                    num_blocks=blocks,torch_memory_limit=kv_cache.torch_memory_limit))
  return blocks
 _STATE=dict(patched=patched,calls=calls)
 for m in modules:m.measure_kv_cache_blocks=patched
 return status()
def status():
 if _STATE is None:return dict(active=False)
 return dict(active=True,extra_reserve_bytes=EXTRA_BYTES,source_pins=PINS,calls=list(_STATE["calls"]),
             generation=os.environ.get("TASK4_LAUNCH_GENERATION"))

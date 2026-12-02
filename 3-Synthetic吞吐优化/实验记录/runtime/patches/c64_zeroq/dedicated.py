import torch
def insert(attn,kv,positions,slot_mapping):
 cache=attn.swa_cache_layer.kv_cache
 bs=attn.swa_cache_layer.block_size
 if cache.dtype==torch.uint8:
  width=cache.numel()//(cache.shape[0]*bs)
  assert width==584,'OnlyV4packedlayout'
  out=cache.view(cache.shape[0],bs,width)
  scale=None
 else:
  out=cache.view(-1,bs,512)
  scale=attn._flashinfer_fp8_kv_scale if cache.dtype==torch.float8_e4m3fn else None
 return torch.ops._C.fused_deepseek_v4_kv_rope_insert(kv,out,slot_mapping,positions,attn.rotary_emb.cos_sin_cache,bs,scale,False)

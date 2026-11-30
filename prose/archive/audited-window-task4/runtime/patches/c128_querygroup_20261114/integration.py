"""Fresh-worker-only opt-in integration; no startup hook installed automatically."""
import hashlib
from pathlib import Path

SOURCE_HASH = "6db441e2e26f5ee03d07c596c2770df5106bd48de12b691a98bde5be9081c8a3"


def install():
    import torch
    from vllm.models.deepseek_v4.nvidia import flashinfer_sparse as mod
    from .kernel import make_tiles, run
    source = Path(mod.__file__)
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_HASH:
        raise RuntimeError("Rebase C128 querygroup against changed upstream source")
    cls = mod.DeepseekV4FlashInferSM120Attention
    original = cls._forward_prefill
    if getattr(original, "_task3_c128_querygroup", False):
        return {"already_installed": True}

    def forward(self, q, compressed_k_cache, swa_k_cache, output,
                attn_metadata, swa_metadata):
        # C4 sparse selection and multimodal visibility are explicitly excluded.
        eligible = (self.compress_ratio == 128 and self.window_size == 128
                    and self.use_fp8_ds_mla_layout
                    and getattr(self, "max_image_tokens", 0) == 0
                    and q.shape[1:] == (64, 512) and output.shape == q.shape
                    and swa_metadata.prefill_left_visible is None
                    and swa_metadata.prefill_right_visible is None
                    and swa_metadata.replay_start is not None
                    and compressed_k_cache is not None and attn_metadata is not None
                    and swa_metadata.block_size == 256
                    and attn_metadata.block_size // 128 == 2)
        if not eligible:
            return original(self, q, compressed_k_cache, swa_k_cache, output,
                            attn_metadata, swa_metadata)
        q = self._prepare_query(q, output)
        main = self._as_sparse_cache(swa_k_cache)
        extra = self._as_sparse_cache(compressed_k_cache)
        tiles = getattr(swa_metadata, "_task3_c128_querygroup_tiles", None)
        if tiles is None:
            starts = swa_metadata.query_start_loc_cpu.tolist()
            host = make_tiles(starts, swa_metadata.num_decodes, 4)
            tiles = torch.tensor(host, dtype=torch.int32, device=q.device).reshape(-1, 3)
            swa_metadata._task3_c128_querygroup_tiles = tiles
        run(q, main, extra, swa_metadata.block_table, attn_metadata.block_table,
            tiles, swa_metadata.query_start_loc, swa_metadata.seq_lens,
            swa_metadata.replay_start, swa_metadata.is_valid_token,
            self.attn_sink, output, num_decode_tokens=swa_metadata.num_decode_tokens,
            scale=self.scale)
    forward._task3_c128_querygroup = True
    cls._forward_prefill = forward
    return {"installed": True, "gpu_gate_passed": False, "source_hash": SOURCE_HASH}

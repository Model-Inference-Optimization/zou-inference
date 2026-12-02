"""Native prefill selector once, then canonicalize its existing output buffer."""
from functools import wraps
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path

_STATE = None


def verify():
    root = Path(__file__).resolve().parents[1]
    manifest = root / 'manifest.json'
    if sha256(manifest.read_bytes()).hexdigest() != os.environ.get('TASK4_CANONICAL_TOPK_SHA256'):
        raise RuntimeError('Exact canonical topk package optin required')
    for name, want in json.loads(manifest.read_text())['files'].items():
        if sha256((root / name).read_bytes()).hexdigest() != want:
            raise RuntimeError('Canonical package drift ' + name)
    for name, want in json.loads((root / 'source-pins.json').read_text()).items():
        if sha256(Path(name).read_bytes()).hexdigest() != want:
            raise RuntimeError('Native/EP V2 source drift ' + name)


def wrap(original, sorter):
    @wraps(original)
    def call(logits, starts, ends, output, num_rows, stride0, stride1, topk):
        if topk != 512 or output.shape[0] != num_rows or output.shape[1] != 512:
            raise RuntimeError('Only exact native prefill topk512 ABI')
        result = original(logits, starts, ends, output, num_rows, stride0, stride1, topk)
        sorter(output)
        return result
    call._task4_canonical_topk = True
    return call


def install(worker):
    global _STATE
    if _STATE is not None or os.environ.get('TASK4_CANONICAL_TOPK') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3':
        raise RuntimeError('Fresh explicit physicalGPU0123 canonical worker required')
    verify()
    c = worker.vllm_config
    p = c.parallel_config
    h = c.model_config.hf_config
    if (p.tensor_parallel_size, p.data_parallel_size, p.pipeline_parallel_size) != (1, 4, 1) or not p.enable_expert_parallel or p.enable_dbo:
        raise RuntimeError('Exact native EPV2 TP1DP4EP4 noDBO required')
    if c.model_config.model != '/home/zoujiarui/aiinfra/models/DeepSeek-V4-Flash-0731' or (h.index_topk, h.index_n_heads, h.index_head_dim) != (512, 64, 128):
        raise RuntimeError('Official 0731 indexer model contract required')
    if (c.speculative_config.method, c.speculative_config.num_speculative_tokens) != ('dspark', 5):
        raise RuntimeError('Existing K5 native profile only')
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers import sparse_attn_indexer as sparse
    original = ops.top_k_per_row_prefill
    if sparse.ops is not ops or getattr(original, '_task4_canonical_topk', False) or Path(inspect.getsourcefile(original)).resolve() != Path(ops.__file__).resolve():
        raise RuntimeError('Exact unwrapped native prefill selector required')
    from .kernel import sort512
    ops.top_k_per_row_prefill = wrap(original, sort512)
    _STATE = dict(active=True, generation=os.environ['TASK4_LAUNCH_GENERATION'],
                  rank=p.data_parallel_rank, selection='unchanged original native prefill topk once',
                  ordering='ascending logical selected ID, original -1 padding last',
                  in_place=True, additional_topk_selection=False, decode_canonicalized=False,
                  graph_compatible=True, gpu_qualified=False, formal_eligible=False)
    return status()


def status():
    return dict(active=False) if _STATE is None else dict(_STATE)

"""Metadata-only cache description. Never initializes/synchronizes CUDA."""
from pathlib import Path
import datetime,hashlib,json,os

ROOT=Path(__file__).resolve().parents[3]


def metadata(worker):
    runner=worker.model_runner;spec=runner.speculator
    device=spec.hidden_states.device
    rank=device.index
    if device.type!='cuda' or rank not in (0,1,2,3):
        raise RuntimeError('Expected already initialized owned CUDA device metadata')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':
        raise RuntimeError('Cache description limited to physical GPU0-3')
    def tensor(t):
        return dict(dtype=str(t.dtype),shape=list(t.shape),stride=list(t.stride()),
                    device=str(t.device),numel=t.numel(),element_size=t.element_size(),
                    storage_offset=t.storage_offset(),is_contiguous=t.is_contiguous(),
                    data_ptr=t.data_ptr())
    layers=[]
    for i,layer in enumerate(spec.model.model.layers):
        a=layer.attn;c=a.swa_cache_layer
        layers.append(dict(layer=i,cache=tensor(c.kv_cache),block_size=c.block_size,
            head_dim=a.head_dim,n_local_heads=a.n_local_heads,padded_heads=a.padded_heads,
            window=a.window_size,compress_ratio=a.compress_ratio,prefix=c.prefix,
            cache_dtype=str(getattr(c,'dtype',None)),
            packed_bytes_per_token=getattr(c,'packed_bytes_per_token',None),
            packed_page_alignment=getattr(c,'packed_page_alignment',None),
            packed_block_stride_alignment=getattr(c,'packed_block_stride_alignment',None)))
    return dict(physical_gpu=rank,pid=os.getpid(),dp_rank=getattr(runner,'dp_rank',None),
        layers=layers,hidden_states=tensor(spec.hidden_states),
        context_slots=tensor(spec._context_slot_mappings),
        layer_group_idx=spec._layer_group_idx,
        draft_kv_cache_group_ids=spec.draft_kv_cache_group_ids,
        num_speculative_steps=spec.num_speculative_steps,num_query_per_req=spec.num_query_per_req,
        native_graph_context_rows=spec._num_graph_context_tokens(1),
        metadata_only=True,cuda_synchronized=False,production_mutation=False)


def describe_context_cache(worker):
    """Parent RPC on idle/new service; one descriptor per rank, exclusive file."""
    result=metadata(worker)
    output=ROOT/'results/context-cache-descriptors-001'
    output.mkdir(parents=True,exist_ok=True)
    target=output/f"rank{result['physical_gpu']}-pid{result['pid']}.json"
    result.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  rank_evidence=str(target))
    with target.open('x') as f:json.dump(result,f,indent=2)
    return result

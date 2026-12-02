"""Strict initial full-K candidate shape and representation contract."""
ROWS=frozenset((256,320))
def selected(*,num_tokens,routed_rows,num_experts,k,n,num_topk=None,quant_mode,activation,planned_tile_m,deterministic_output=False):
    return bool(num_tokens in ROWS and routed_rows==num_tokens*6
        and (num_experts,k,n)==(64,4096,2048)
        and (num_topk is None or num_topk==6)
        and quant_mode=='w4a8_mx' and activation=='silu'
        and planned_tile_m==16 and not deterministic_output)

def can_materialize(kw):
    return selected(**{k:kw[k] for k in ('num_tokens','routed_rows','num_experts','k','n','quant_mode','activation','planned_tile_m','deterministic_output')}) and kw.get('w4a8_repacked') is True and kw.get('share_input_across_experts') is True

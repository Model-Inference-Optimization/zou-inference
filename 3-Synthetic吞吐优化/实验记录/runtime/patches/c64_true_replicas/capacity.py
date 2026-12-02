"""Capacity formula from installed FlashInfer SM120 native decode plan; CPU only."""
def workspace_capacity(*,max_requests,speculative_tokens,heads,window,index_topk,max_model_len,alignment=16,rounding=16*1024*1024):
    assert max_requests>0 and speculative_tokens>=0 and heads>0 and window>0 and max_model_len>0
    tokens=max_requests*(1+speculative_tokens)
    scratch_heads=heads if heads==8 else (heads+15)//16*16
    # Target causal SWA is window; DSpark noncausal SWA aligns window+K to64.
    target_swa=window;draft_swa=(window+speculative_tokens+63)//64*64
    c128=( (max_model_len+127)//128 +63)//64*64
    routes=[('target-swa',target_swa,0),('target-c4',target_swa,index_topk),('target-c128',target_swa,c128),('draft-swa',draft_swa,0)]
    rows=[]
    for name,primary,extra in routes:
        chunks=(primary+63)//64+(extra+63)//64
        shapes=[([tokens*scratch_heads*chunks*512],2,alignment),([tokens*scratch_heads*chunks],4,alignment),([tokens,heads],4,4)]
        offset=0
        for shape,itemsize,a in shapes:
            offset=(offset+a-1)//a*a
            n=1
            for x in shape:n*=x
            offset+=n*itemsize
        rows.append({'route':name,'tokens':tokens,'heads':heads,'primary_topk':primary,'extra_topk':extra,'chunks':chunks,'requirements':shapes,'bytes':offset})
    exact=max(x['bytes'] for x in rows)
    return {'source':'native variant0 chunks=ceil(primary/64)+ceil(extra/64), scratchheads rounded16, bf16partial512+fp32partialLSE+fp32outputLSE','exact_upper_bound_bytes':exact,'reserved_bytes':max(128*1024*1024,(exact+rounding-1)//rounding*rounding),'rounding_bytes':rounding,'routes':rows}

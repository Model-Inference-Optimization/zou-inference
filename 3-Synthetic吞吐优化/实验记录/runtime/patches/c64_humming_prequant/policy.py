"""CPU-only contract for MXFP8 K32 Humming pre-AG transport."""
H,I,LOCAL_E,GLOBAL_E,TOPK,CAPACITY=4096,2048,64,256,6,8576
SCHEMA=('humming-native-mxfp8',H,32,'float8e4m3','float8e8m0','rowmajor-packed-int32')

def target(moe):
    p=moe.moe_parallel_config
    return (moe.moe_backend=='humming' and
            (p.tp_size,p.dp_size,p.ep_size,p.pcp_size,p.sp_size)==(1,4,4,1,1) and p.use_ep)

def validate(moe,q):
    if not target(moe):raise RuntimeError('Expected Humming TP1/DP4/EP4')
    p=moe.moe_parallel_config
    if p.all2all_backend!='allgather_reducescatter' or p.enable_eplb:raise RuntimeError('AgRs without EPLB required')
    if (moe.hidden_dim,moe.intermediate_size_per_partition,moe.num_local_experts,
        moe.num_experts,moe.experts_per_token)!=(H,I,LOCAL_E,GLOBAL_E,TOPK):raise RuntimeError('Humming geometry changed')
    if moe.has_bias or moe.swiglu_limit!=10.:raise RuntimeError('Bias-free clamp10 required')
    if getattr(q,'w1_bias',None) is not None or getattr(q,'w2_bias',None) is not None:raise RuntimeError('Bias outside contract')
    for part in ('w1','w2'):
        c=getattr(q,part+'_humming_config')
        if (c.a_dtype.dtype_str,c.b_dtype.dtype_str,c.as_dtype.dtype_str)!=('float8e4m3','float4e2m1','float8e8m0'):raise RuntimeError('Native A8/B4/E8M0 required')
        if (c.input_scale_group_size,c.weight_scale_group_size)!=(32,32):raise RuntimeError('K32 scales required')
        mode=c.input_quant_mode
        if mode.value!='dynamic_group' or mode.has_secondary_scale:raise RuntimeError('Dynamic group-only activation required')
        if c.pad_shape_n or c.pad_shape_k:raise RuntimeError('Padded weights outside contract')
        if getattr(q,part+'_hadamard_block_size',None) not in (None,0,1):raise RuntimeError('Hadamard outside contract')
        if getattr(q,part+'_input_scale',None) is not None or getattr(q,part+'_input_scale_2',None) is not None:raise RuntimeError('Unexpected static activation scales')
    if (q.w1_humming_config.shape_n,q.w1_humming_config.shape_k,q.w2_humming_config.shape_n,q.w2_humming_config.shape_k)!=(2*I,H,H,I):raise RuntimeError('Projection shapes changed')
    return SCHEMA

def pool_key(domain,capacity=CAPACITY):
    if domain not in ('eager','graph') or capacity!=CAPACITY:raise ValueError('Explicit domain and local8576 capacity required')
    return ('c64_humming_prequant_v1',domain,capacity,*SCHEMA)

def check_rows(rows):
    if type(rows) is not int or not 0<=rows<=CAPACITY:raise ValueError('Local attention rows exceed8576')
    return rows

from c64_humming_prequant.policy import CAPACITY,H,check_rows,target,validate
GLOBAL_CAPACITY=CAPACITY*4
SCHEMA=('humming-singlepacket-v2',H,32,6,'FP8bytes','packedUE8M0','nativeDPsizes')
def packet_stride(id_size):
    if id_size not in (4,8):raise ValueError('ID32/64 only')
    return ((4248+6*id_size+15)//16)*16
def pool_key(domain):
    if domain not in ('eager','graph'):raise ValueError('Explicit domain required')
    return (*SCHEMA,domain,CAPACITY,GLOBAL_CAPACITY)
def global_rows(sizes,rank,rows):
    if len(sizes)!=4 or any(type(v) is not int or not 0<=v<=CAPACITY for v in sizes):raise RuntimeError('Native DP counts outside capacity')
    if rank not in range(4) or sizes[rank]!=rows:raise RuntimeError('Native local count mismatch')
    total=sum(sizes)
    if not 0<total<=GLOBAL_CAPACITY:raise RuntimeError('Global row capacity')
    return total

def select_path(sizes):
    """All-rank CPU metadata only. Unknown/multirank-prefill use parent FP8 multiAG."""
    if len(sizes)!=4 or any(type(v) is not int or not 0<=v<=CAPACITY for v in sizes):raise RuntimeError('Invalid native DP count metadata')
    if not all(v>0 for v in sizes):return 'multi','zero-rank-or-idle-shape'
    if max(sizes)<=160:return 'packet','all-short-local-max160'
    if sorted(sizes)==[80,80,80,4175]:return 'packet','qualified-one-prefill4175'
    return 'multi','unknown-or-multiple-prefill'

"""Fixed-pointer compact segments to equal-width BF16 RS. Import CPU-inert."""
def pack_into(inp,padded,counts):
    import triton
    from .triton_kernel import pack_kernel
    h=inp.shape[1];w=max(counts)
    pack_kernel[(triton.cdiv(4*w*h,1024),)](inp,padded,h,w,*counts,BLOCK=1024)

def execute(comm,inp,out,padded,received,counts):
    pack_into(inp,padded,counts)
    comm.reduce_scatter(received,padded)
    out.copy_(received[:out.shape[0]])

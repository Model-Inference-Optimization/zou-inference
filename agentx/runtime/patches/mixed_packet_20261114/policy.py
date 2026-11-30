"""Rank-identical mixed packet selection; no CUDA import."""
MIN_ROWS=513
MAX_LOCAL_ROWS=8192
MAX_GLOBAL_ROWS=4*MAX_LOCAL_ROWS

def mixed_counts(sizes):
    if sizes is None or len(sizes)!=4:
        return False
    values=tuple(int(n) for n in sizes)
    return all(0<=n<=MAX_LOCAL_ROWS for n in values) and MIN_ROWS<=sum(values)<=MAX_GLOBAL_ROWS

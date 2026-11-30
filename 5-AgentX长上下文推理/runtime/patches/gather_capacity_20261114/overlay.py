"""Install after reviewed gather installer in a fresh worker, before any lease."""
from __future__ import annotations
from .pool import GatherBestFitPool
_INSTALLED=False

def install(*,max_cached_bytes=1024**3):
    global _INSTALLED
    from workspace_reuse_20261114 import moe_gather
    if not moe_gather._installed or moe_gather._pool is None:
        raise RuntimeError('Install reviewed MoE gather scope before best-fit pool')
    if _INSTALLED:return status()
    previous=moe_gather._pool.status()
    if previous['leases'] or previous['cached_bytes']:
        raise RuntimeError('Select new gather pool only before first fresh-worker lease')
    moe_gather._pool=GatherBestFitPool(max_cached_bytes=max_cached_bytes)
    _INSTALLED=True
    return status()

def status():
    from workspace_reuse_20261114 import moe_gather
    return {'installed':_INSTALLED,'scope':'reviewed complete MoERunner consumer scope',
            'pool':moe_gather._pool.status() if _INSTALLED else None,
            'capture':'native original allocations','GPU_qualified':False}

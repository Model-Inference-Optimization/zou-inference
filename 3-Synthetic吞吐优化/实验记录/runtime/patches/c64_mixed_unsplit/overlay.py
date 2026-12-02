"""Whole mixed eager batches using the existing real-count DP agreement."""
from __future__ import annotations
from collections import Counter
from dataclasses import replace
from pathlib import Path
import functools,hashlib,json,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
_STATE=None
COUNTERS=Counter()

def verify_sources():
    pins=json.loads((HERE/'source-pins.json').read_text())
    for path,digest in pins.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('mixed unsplit source drift: '+path)
    return pins

def wrap_sync(native):
    @functools.wraps(native)
    def sync(*args,**kwargs):
        desc,state=native(*args,**kwargs)
        lanes=getattr(state,'task3_lane_counts',())
        if not lanes:return desc,state
        counts=tuple(int(n) for n in state.num_tokens_across_dp.tolist())
        if (len(counts)!=4 or min(counts)<2 or max(counts)>8576 or max(counts)<=160
                or desc.cg_mode.name!='NONE' or not state.eager or desc.num_ubatches!=2
                or len(lanes)!=2 or any(len(lane)!=4 for lane in lanes)
                or any(sum(lane[r] for lane in lanes)!=counts[r] for r in range(4))
                or desc.num_tokens not in counts):
            raise RuntimeError('unexpected ragged mixed execution contract')
        # Native eager prepares one attention metadata instance and forwards its
        # actual whole-row vector through DPMetadata. No extra agreement, no
        # max-rank padding, no persistent mutation of the two-lane runner.
        COUNTERS['whole_mixed_steps']+=1
        COUNTERS['global_real_rows']+=sum(counts)
        return replace(desc,num_ubatches=1),replace(state,task3_lane_counts=())
    sync._syn_c64_mixed_unsplit=True
    return sync

def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('fresh worker required')
    if os.environ.get('SYN_C64_MIXED_UNSPLIT')!='1':raise RuntimeError('explicit opt-in required')
    pins=verify_sources()
    from balanced_k4_20261115 import ragged_overlay as ragged
    from balanced_k4_20261115.overlay import eligible
    p=worker.vllm_config.parallel_config
    if not eligible(worker.vllm_config) or p.num_ubatches!=2 or p.enable_fault_tolerance:
        raise RuntimeError('qualified TP1 DP4 EP4 K4 profile required')
    if ragged._STATE is not None or getattr(ragged.compiled_sync,'_syn_c64_unsplit_factory',False):
        raise RuntimeError('install before parent extension initialization')
    original=ragged.compiled_sync
    def factory(namespace,sync_cls):return wrap_sync(original(namespace,sync_cls))
    factory._syn_c64_unsplit_factory=True
    ragged.compiled_sync=factory
    _STATE={'installed':True,'mixed_rows_threshold':160,'mixed_num_ubatches':1,
            'pure_decode':'unchanged native FULL path','additional_collectives':0,
            'inter_rank_padding':False,'source_pins':pins,'GPU_qualified':False}
    return status()

def status():return {'installation':_STATE,'counters':dict(COUNTERS)}

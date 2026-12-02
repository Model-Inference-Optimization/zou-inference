"""Exact stable-prefillV2 config plus new independently gated decode child."""
from hashlib import sha256
import importlib.util
import os
from pathlib import Path
import sys
from decode_contracts import PARENT,PACKAGE,PARENT_MANIFEST,PRIMITIVE,PRIMITIVE_MANIFEST,verify_package,receipt


def build(run_id,prefill_gate,decode_gate):
    verify_package(PARENT,PARENT_MANIFEST);verify_package(PRIMITIVE,PRIMITIVE_MANIFEST);gate=receipt(decode_gate)
    saved=sys.modules.get('contracts');prior=list(sys.path)
    try:
        sys.path.insert(0,str(PARENT))
        helper_spec=importlib.util.spec_from_file_location('contracts',PARENT/'contracts.py');helper=importlib.util.module_from_spec(helper_spec);sys.modules['contracts']=helper;helper_spec.loader.exec_module(helper)
        spec=importlib.util.spec_from_file_location('_decode_parent_config',PARENT/'build_config.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
        cfg=mod.build(run_id,prefill_gate)
    finally:
        sys.path[:]=prior
        if saved is None:sys.modules.pop('contracts',None)
        else:sys.modules['contracts']=saved
    argv=cfg['argv'];i=argv.index('--worker-extension-cls')+1
    if argv[i]!='stablesel.worker.StableCutoffWorker':raise RuntimeError('Exact immutableprefillV2 required')
    argv[i]='worker.StableDecodeWorker';e=cfg['environment'];e['PYTHONPATH']=str(PACKAGE)+':'+e['PYTHONPATH']
    e.update(TASK4_STABLE_DECODE='1',TASK4_STABLE_DECODE_SHA256=sha256((PACKAGE/'manifest.json').read_bytes()).hexdigest(),
        TASK4_STABLE_DECODE_GATE=gate['path'],TASK4_STABLE_DECODE_GATE_SHA256=gate['sha256'])
    cfg['provenance']['stable_decode']=dict(gate=gate,hostmax_uncompressed=True,compress_ratio=4,
        padded_width_max=81920,extended81920_GPUgate_required=True,private_stream_slots=8,noDBO=True,
        native_decode_once=True,no_hot_host_read=True,formal_eligible=False,numerical_limits=dict(relative_l2_max=.03,cosine_min=.999))
    return cfg

"""Exact EP V2 + canonical prefill ordering; no lifecycle operations."""
from hashlib import sha256
import importlib.util
from pathlib import Path

W = Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')


def build(run_id, parent=None, package=None):
    parent = parent or W / 'ep-native-deterministic-v2'
    package = package or W / 'ep-canonical-topk'
    spec = importlib.util.spec_from_file_location('_canonical_ep_parent', parent / 'build_config.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = module.make_config(run_id)
    argv = cfg['argv']
    i = argv.index('--worker-extension-cls') + 1
    if argv[i] != 'epdiag.worker.DeterministicEPProbeWorker':
        raise RuntimeError('Exact EP V2 ancestor required')
    argv[i] = 'canonical.worker.CanonicalTopKWorker'
    cfg['environment']['PYTHONPATH'] = str(package) + ':' + str(parent)
    cfg['environment']['TASK4_CANONICAL_TOPK'] = '1'
    cfg['environment']['TASK4_CANONICAL_TOPK_SHA256'] = sha256((package / 'manifest.json').read_bytes()).hexdigest()
    cfg['provenance']['canonical_topk'] = dict(prefill_only=True, selection_changed=False,
        selected_membership_preserved=True, order='ascending logical ID, -1 last', formal_eligible=False)
    return cfg

"""CPU-only evidence admission for explicit future context activation."""
from pathlib import Path
import hashlib,json
from . import runtime
P=Path(__file__).resolve().parent
ROOT=P.parents[2]
SEAL=P/'activation-seal-001.json'
FILES=('runtime.py','policy.py','gpu_gate.py','alias_gate.py','alias_extension.py')

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def validate(seal_path=SEAL):
    """Pure file evidence checks; does not import torch or install anything."""
    seal_path=Path(seal_path);seal=json.loads(seal_path.read_text())
    if seal.get('schema')!='context-activation-v1' or seal.get('passed') is not True:
        raise RuntimeError('Explicit complete context activation seal required')
    if set(seal.get('sources',{}))!=set(FILES):raise RuntimeError('Incomplete source admission')
    for name,digest in seal['sources'].items():
        if sha(P/name)!=digest:raise RuntimeError('Admitted context source changed: '+name)
    gate_dir=ROOT/'results/context-alias-gate-001'
    gate_sha=seal['sources']['alias_gate.py']
    if set(seal.get('ranks',{}))!={'0','1','2','3'}:raise RuntimeError('All4rank evidence required')
    for rank in range(4):
        evidence=gate_dir/f'rank{rank}.json';entry=seal['ranks'][str(rank)]
        if sha(evidence)!=entry['sha256']:raise RuntimeError('Rank evidence changed')
        j=json.loads(evidence.read_text())
        if (j.get('passed') is not True or j.get('physical_gpu')!=rank
            or j.get('source_sha256')!=gate_sha or len(j.get('cases',[]))!=12
            or not j.get('actual_alias_layout') or not j.get('actual_native_model_methods')
            or not j.get('private_backing_only') or j.get('production_cache_mutation') is not False
            or j.get('actual_query_graph_qualified') is not False
            or j.get('draft_ids_qualified') is not False):
            raise RuntimeError('Incomplete alias qualification: rank'+str(rank))
        for case in j['cases']:
            if (not case.get('shared_private_backing') or not case.get('block_sets_disjoint')
                or not case.get('prefix_after_overflow') or not case.get('immutable_inputs')
                or not case.get('untouched_bytes_unchanged') or case.get('groups')!=[1,0,1]):
                raise RuntimeError('Incomplete alias fixture qualification')
    for rank in range(4):
        evidence=ROOT/'results/context-projection-gate-003'/f'rank{rank}.json'
        if sha(evidence)!=seal['projection_ranks'][str(rank)]['sha256']:
            raise RuntimeError('Projection rank evidence changed')
        j=json.loads(evidence.read_text())
        if (j.get('passed') is not True or j.get('physical_gpu')!=rank or len(j.get('cases',[]))!=70
            or j.get('source_sha256')!=seal['sources']['gpu_gate.py']):
            raise RuntimeError('Four-rank projection qualification required')
    # runtime/policy/helper hashes are tied to saved pre-GPU CPU evidence;
    # gate itself ties alias_gate to its exact executed source hash.
    cpu=P/'cpu-evidence-003.json'
    if sha(cpu)!=seal.get('cpu_evidence_sha256'):raise RuntimeError('CPU admission evidence changed')
    j=json.loads(cpu.read_text())
    if j.get('passed') is not True or j.get('cuda_initialized') is not False:raise RuntimeError('CPU gate required')
    for name in ('runtime.py','policy.py','gpu_gate.py'):
        if j['files'].get(name)!=seal['sources'][name]:raise RuntimeError('Pre-GPU CPU inventory differs')
    pins=runtime.check_source_pins()
    return dict(admitted=True,seal=str(seal_path),seal_sha256=sha(seal_path),sources=seal['sources'],
                native_source_pins=pins,alias_four_rank_gate=True,
                full_request_graph_qualified=False,draft_ids_qualified=False)

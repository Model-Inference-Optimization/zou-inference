"""Exact C4 host/compressed geometry; CPU-only and inert."""
from hashlib import sha256
import json
from pathlib import Path

W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
PRIMITIVE=W/'stable-cutoff-primitive-v2'
PARENT=W/'ep-stable-cutoff-v2'
PACKAGE=W/'ep-stable-decode-v1'
PRIMITIVE_MANIFEST='481b011aecd25b5ab779b327cf5bd559ecab8ab14357878d9779698651b90d9b'
PARENT_MANIFEST='6093c44bfe44176d7e76b8e3884182cb7db04e345ea1cdd087fb0e200212a722'
KERNEL_SHA='1781bf3c56e4f989e348fe814fb1b0747a342251da5f63ed4403fe4cbcd0d7bf'
MAX_WIDTH=81920


def require(ok,message):
    if not ok:raise RuntimeError(message)


def width_bound(logits_width,uncompressed_max):
    require(type(logits_width)is int and 1<=logits_width<=MAX_WIDTH,'C4 padded logits width1..81920 required')
    require(type(uncompressed_max)is int and 0<=uncompressed_max<=327680,'Actual uncompressed C4 host max bound required')
    # Original metadata max_seq_len is uncompressed while actual row_ends are
    # floor-divided by4. Never ceiling-divide or silently drop a real column.
    return min(logits_width,max(1,uncompressed_max//4))


def verify_package(root,manifest):
    root=Path(root)
    require(sha256((root/'manifest.json').read_bytes()).hexdigest()==manifest,'Exact package manifest '+str(root))
    for n,h in json.loads((root/'manifest.json').read_text())['files'].items():
        require(sha256((root/n).read_bytes()).hexdigest()==h,'Exact package source '+str(root/n))


def receipt(path):
    p=Path(path);d=json.loads(p.read_text())
    require(d.get('status')=='stable-decode-primitive-passed'and d.get('passed')is True,'Passed actual persistent+repair gate required')
    require(d.get('parent_kernel_sha256')==KERNEL_SHA and d.get('fullwidth81920_tested')is True,'Actual81920 extended native-kernel gate required')
    require(d.get('fullwidth81920_graph_tested')is True and d.get('bound_violation_failed')is True,'Actual fullwidth graph/bound failure control required')
    require(d.get('dynamic_rowends_graph_tested')is True,'Actual graph row_ends growth/shrink required')
    require(d.get('model_integrated')is False and d.get('formal_eligible')is False,'Primitive-only receipt required')
    require(d.get('cases',0)>=18 and d.get('two_private_graph_streams')is True,'Bounded case/graph receipt incomplete')
    require(len(d.get('checks',[]))==18 and all(x.get('exact_oracle')is True and x.get('guards')is True and x.get('last_real_column_retained')is True for x in d['checks']),'Complete actual raw gate checks required')
    return dict(path=str(p),sha256=sha256(p.read_bytes()).hexdigest())

from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent

def verify():
    import vllm
    root=HERE.parents[2]
    if root.name!='syn-c64-gpu0123-20261127' or HERE.parent.name!='patches':raise RuntimeError('Isolated installed path required')
    site=Path(vllm.__file__).resolve().parent.parent
    pins=json.loads((HERE/'dependency-pins.json').read_text())
    for scope,base in [('native',site),('parent',root)]:
        for rel,want in pins[scope].items():
            got=hashlib.sha256((base/rel).read_bytes()).hexdigest()
            if got!=want:raise RuntimeError('Dependency drift '+scope+':'+rel)
    own=json.loads((HERE/'source-pins.json').read_text())
    for name,want in own.items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=want:raise RuntimeError('Prequant proposal source drift '+name)
    return pins

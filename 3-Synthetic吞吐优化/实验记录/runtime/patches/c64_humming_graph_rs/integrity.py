from pathlib import Path
import hashlib
import json

HERE = Path(__file__).resolve().parent


def verify():
    import vllm
    root = HERE.parents[2]
    if root.name != 'syn-c64-gpu0123-20261127' or HERE.parent.name != 'patches':
        raise RuntimeError('Isolated proposal deployment only')
    native = Path(vllm.__file__).resolve().parent.parent
    pins = json.loads((HERE / 'dependency-pins.json').read_text())
    for scope, base in [('native', native), ('parent', root)]:
        for rel, want in pins[scope].items():
            if hashlib.sha256((base / rel).read_bytes()).hexdigest() != want:
                raise RuntimeError('Dependency drift ' + scope + ':' + rel)
    for name, want in json.loads((HERE / 'source-pins.json').read_text()).items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != want:
            raise RuntimeError('Graph RS source drift ' + name)
    return pins

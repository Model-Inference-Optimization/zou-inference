"""CPU-only generate an isolated native launch-wrapper cap; no GPU/install."""
from __future__ import annotations
import ast,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
DYNAMIC_SHA='335bce6271c66989a08ea3a00b023e5a07a6746a459e4bd715c4a068f5ac638a'
OLD='grid = (*self.cluster_shape_mn, max_active_clusters)'
NEW='grid = (*self.cluster_shape_mn, cutlass.min(max_active_clusters, Int32(160)))'


def generate():
    raw=(HERE/'native-dynamic.txt').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=DYNAMIC_SHA:raise RuntimeError('Native dynamic snapshot drift')
    text=raw.decode();tree=ast.parse(text)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='MoEDynamicKernelBackend')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='__call__')
    first=min([fn.lineno]+[d.lineno for d in fn.decorator_list])
    body='\n'.join(text.splitlines()[first-1:fn.end_lineno])+'\n'
    if body.count(OLD)!=1 or body.count('max_active_clusters')!=6 or body.count('cooperative=True')!=1:raise RuntimeError('Exact native launch ABI changed')
    changed=body.replace(OLD,NEW,1)
    phase='if cutlass.const_expr(self.external_materialized_fc1):'
    if changed[changed.index(phase):]!=body[body.index(phase):]:raise RuntimeError('Materialized FC1/FC2 launch changed')
    return '''"""Generated frontend-only cooperative grid cap160. No import-time install.

The native CUDA kernel and all materialized phase launches remain unchanged.
This class only changes its inherited launch wrapper's frontend grid argument.
"""
from b12x.moe._shared.kernels import dynamic as _native_dynamic
for _key,_value in vars(_native_dynamic).items():
    if not (_key.startswith('__') and _key.endswith('__')):
        globals()[_key]=_value
from b12x.moe._shared.kernels.silu import MoEDynamicKernelSilu as _OriginalSilu

class FrontendCap160Silu(_OriginalSilu):
'''+changed


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    value=generate()
    with a.output.open('x')as f:f.write(value)
    print(json.dumps(dict(path=str(a.output),sha256=hashlib.sha256(value.encode()).hexdigest(),GPU_compiled=False)))

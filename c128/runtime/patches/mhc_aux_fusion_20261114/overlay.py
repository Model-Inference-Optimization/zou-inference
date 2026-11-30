"""Isolated opt-in rewrite of non-final target aux reconstruction only."""
from __future__ import annotations
import __future__,ast,functools,hashlib,inspect,json,textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent
V=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm')
OLD="""aux_recon = mhc_post_tilelang(
            hidden_states, residual, post_mix, res_mix
        )
        aux_hidden_state = aux_recon.mean(dim=1)"""
NEW="""if idx + 1 == self.end_layer:
            aux_recon = mhc_post_tilelang(
                hidden_states, residual, post_mix, res_mix
            )
            aux_hidden_state = aux_recon.mean(dim=1)
        else:
            aux_recon = None
            aux_hidden_state = _task3_mhc_aux_mean_20261114(
                hidden_states, residual, post_mix, res_mix
            )"""
_STATE=None

def verify_sources():
    pins=json.loads((HERE/'source-pins.json').read_text())
    for rel,digest in pins.items():
        if hashlib.sha256((V/rel).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('MHC source drift: '+rel)
    return pins

def transformed_source():
    verify_sources()
    raw=(V/'models/deepseek_v4/nvidia/model.py').read_text();tree=ast.parse(raw)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DeepseekV4Model')
    f=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
    source=textwrap.dedent("".join(raw.splitlines(keepends=True)[f.lineno-1:f.end_lineno]))
    body=ast.parse(source).body[0]
    matches=[]
    for branch in ast.walk(body):
        if not isinstance(branch,ast.If) or ast.unparse(branch.test)!='idx + 1 in self.aux_hidden_state_layers':
            continue
        statements=branch.body
        for j,statement in enumerate(statements[:-1]):
            if (isinstance(statement,ast.Assign) and ast.unparse(statement.targets[0])=='aux_recon'
                    and isinstance(statement.value,ast.Call) and ast.unparse(statement.value.func)=='mhc_post_tilelang'
                    and isinstance(statements[j+1],ast.Assign)
                    and ast.unparse(statements[j+1].targets[0])=='aux_hidden_state'
                    and ast.unparse(statements[j+1].value)=='aux_recon.mean(dim=1)'):
                matches.append((statement,statements[j+1]))
    if len(matches)!=1:raise RuntimeError('Native aux reconstruction AST anchor changed')
    first,last=matches[0];lines=source.splitlines(keepends=True)
    indent=' '*first.col_offset
    block=''.join(lines[first.lineno-1:last.end_lineno])
    native=textwrap.dedent(block)
    replacement=(indent+'if idx + 1 == self.end_layer:\n'+textwrap.indent(native,indent+'    ')
        +indent+'else:\n'+indent+'    aux_recon = None\n'
        +indent+'    aux_hidden_state = _task3_mhc_aux_mean_20261114(\n'
        +indent+'        hidden_states, residual, post_mix, res_mix\n'+indent+'    )\n')
    candidate=''.join(lines[:first.lineno-1])+replacement+''.join(lines[last.end_lineno:])
    ast.parse(candidate)
    return source,candidate

def install(*,min_rows=256):
    global _STATE
    if _STATE is not None:return status()
    import torch
    from vllm.models.deepseek_v4.nvidia.model import DeepseekV4Model
    from vllm.model_executor.kernels.mhc.tilelang import mhc_post_tilelang
    from .kernel import post_mean
    source,candidate=transformed_source();original=DeepseekV4Model.forward
    actual=textwrap.dedent(inspect.getsource(original)).strip()
    if actual!=source.strip():raise RuntimeError('Target forward already changed: coordinate overlays first')
    state={'installed':False,'min_rows':int(min_rows),'fused_calls':0,'native_calls':0,'saved_reconstruction_bytes':0}
    def choose(x,residual,post,comb):
        qualified=(x.device.type=='cuda' and x.dtype==torch.bfloat16 and x.ndim==2 and x.shape[1]==4096 and x.shape[0]>=state['min_rows'] and residual.shape[1]==4 and all(t.is_contiguous() for t in (x,residual,post,comb)))
        if not qualified:
            if not torch.compiler.is_compiling():state['native_calls']+=1
            return mhc_post_tilelang(x,residual,post,comb).mean(dim=1)
        if not torch.compiler.is_compiling():
            state['fused_calls']+=1
            state['saved_reconstruction_bytes']+=2*residual.numel()*residual.element_size()
        return post_mean(x,residual,post,comb)
    scope={};globals_=dict(original.__globals__)
    globals_['_task3_mhc_aux_mean_20261114']=choose
    exec(compile(candidate,str(HERE/'overlay.py')+':forward','exec',flags=__future__.annotations.compiler_flag,dont_inherit=True),globals_,scope)
    replacement=functools.update_wrapper(scope['forward'],original)
    replacement._task3_mhc_aux_fusion=True
    DeepseekV4Model.forward=replacement
    state.update(installed=True,source_pins=verify_sources(),policy='nonfinal aux only; final recon and native small rows preserved')
    _STATE=state
    return status()

def status():return dict(_STATE) if _STATE is not None else {'installed':False}

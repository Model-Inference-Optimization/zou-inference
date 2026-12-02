"""Pinned AST changes for attention output and combined MoE output only."""
import ast
import hashlib
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RUNTIME = Path('/home/zoujiarui/aiinfra/task7/runtime/vllm-0.34.0-managed/lib/python3.12/site-packages/vllm')
TARGETS = {
    'vllm.model_executor.layers.linear':
        ('model_executor/layers/linear.py','RowParallelLinear','forward','output_parallel',
         "self.prefix.endswith('.attn.wo_b')"),
    'vllm.model_executor.layers.fused_moe.runner.moe_runner':
        ('model_executor/layers/fused_moe/runner/moe_runner.py','MoERunner',
         '_maybe_reduce_final_output','states',"'.ffn.experts' in self.layer_name"),
}


class Rewrite(ast.NodeTransformer):
    def __init__(self, cls, method, argument, condition):
        self.cls,self.method,self.argument,self.condition=cls,method,argument,condition
        self.in_class=self.in_method=False
        self.count=0
    def visit_ClassDef(self,node):
        prior=self.in_class;self.in_class=node.name==self.cls
        node=self.generic_visit(node);self.in_class=prior;return node
    def visit_FunctionDef(self,node):
        prior=self.in_method;self.in_method=self.in_class and node.name==self.method
        node=self.generic_visit(node);self.in_method=prior;return node
    def visit_Call(self,node):
        node=self.generic_visit(node)
        if (self.in_method and isinstance(node.func,ast.Name)
                and node.func.id=='tensor_model_parallel_all_reduce'):
            if len(node.args)!=1 or ast.unparse(node.args[0])!=self.argument:
                raise RuntimeError('Native SUM call changed')
            self.count+=1
            return ast.copy_location(ast.IfExp(test=ast.parse(self.condition,mode='eval').body,
                body=ast.Call(func=ast.Name(id='_prose_fp8_sum',ctx=ast.Load()),
                              args=node.args,keywords=[]),orelse=node),node)
        return node


def transform(fullname,source):
    relative,cls,method,argument,condition=TARGETS[fullname]
    site=os.environ.get('PROSE_FP8_SUM_SITE','both')
    if site not in ('both','attention','moe'):raise RuntimeError('Unknown FP8 SUM site')
    enabled = site=='both' or (site=='attention' and fullname.endswith('.linear')) or (site=='moe' and fullname.endswith('.moe_runner'))
    if not enabled:return ast.fix_missing_locations(ast.parse(source))
    tree=ast.parse(source)
    rewrite=Rewrite(cls,method,argument,condition);tree=rewrite.visit(tree)
    if rewrite.count!=1:raise RuntimeError('Expected exactly one SUM site: '+relative)
    tree.body.extend(ast.parse('from sum_op import install as _prose_sum_install\n'
        '_prose_sum_install()\nfrom sum_op import sum_activations as _prose_fp8_sum\n').body)
    return ast.fix_missing_locations(tree)


class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):
        relative=TARGETS[fullname][0]
        expected=json.loads((ROOT/'source_pins.json').read_text())[relative]
        data=Path(self.path).read_bytes()
        if Path(self.path).resolve()!=(RUNTIME/relative).resolve() or hashlib.sha256(data).hexdigest()!=expected:
            raise RuntimeError('FP8 SUM native source mismatch: '+relative)
        return compile(transform(fullname,data.decode()),self.path,'exec')


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname not in TARGETS:return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.origin is None:raise ImportError(fullname)
        spec.loader=Loader(fullname,spec.origin);return spec


def install():
    if any(n in sys.modules for n in TARGETS):raise RuntimeError('Install before native model imports')
    pins=json.loads((ROOT/'source_pins.json').read_text())
    for relative,expected in pins.items():
        if hashlib.sha256((RUNTIME/relative).read_bytes()).hexdigest()!=expected:
            raise RuntimeError('FP8 dependency drift: '+relative)
    sys.meta_path.insert(0,Finder())

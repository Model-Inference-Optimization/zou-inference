"""Exact early AgRs compatibility extension for the reviewed native DBO worker.

Same platform/backend extension as the previous task4 nightly bootstrap; keeps
all unsupported-feature and shape validation, changes no installed file.
"""
import ast
from hashlib import sha256
import importlib.abc
import importlib.machinery
import os
from pathlib import Path
import sys

CONFIG_SHA='cbf7bf7715a95bc927082b025b0bb5a0b0bfcc1d23719287542ad0cb08f031b8'
ANCHOR='            assert a2a_backend in supported_backends, (\n'
INJECTION='''            if (a2a_backend == "allgather_reducescatter"
                and self.parallel_config.tensor_parallel_size == 1
                and self.parallel_config.data_parallel_size == 4
                and self.parallel_config.enable_expert_parallel
                and self.parallel_config.enable_dbo
                and self.parallel_config.num_ubatches == 2
                and not self.parallel_config.enable_eplb
                and self.parallel_config.worker_extension_cls == "raggedoff.worker.PrefillNoRaggedWorker"
                and current_platform.is_cuda()):
                supported_backends.append("allgather_reducescatter")
'''
MARKER='\nVllmConfig._task4_native_dbo_config_compat = True\n'


def patch(source):
    if sha256(source.encode()).hexdigest()!=CONFIG_SHA or source.count(ANCHOR)!=1:
        raise RuntimeError('Exact current vLLM config source/anchor required')
    output=source.replace(ANCHOR,INJECTION+ANCHOR,1)+MARKER
    ast.parse(output)
    return output


class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):
        return compile(patch(Path(self.path).read_text()),self.path,'exec',dont_inherit=True)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname!='vllm.config.vllm':return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.origin is None:raise RuntimeError('Exact config module missing')
        spec.loader=Loader(fullname,spec.origin)
        return spec


def install():
    if os.environ.get('TASK4_PREFILL_NO_RAGGED')!='1' or os.environ.get('TASK4_PREFILL_TILED')!='1' or os.environ.get('TASK4_NATIVE_RAGGED') is not None or os.environ.get('TASK4_TILED_DECODE')!='1' or os.environ.get('TASK4_NATIVE_DBO_CONFIG_COMPAT')!='1' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':
        raise RuntimeError('Explicit physical0123 native DBO config extension only')
    if 'vllm.config.vllm'in sys.modules:raise RuntimeError('Install before any config import')
    sys.meta_path.insert(0,Finder())

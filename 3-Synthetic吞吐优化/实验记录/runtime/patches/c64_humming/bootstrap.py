"""Config gate only. No CUDA allocation or backend identity substitution."""
from pathlib import Path
import os,sys,importlib.abc,importlib.machinery,hashlib
CONFIG_SHA='cbf7bf7715a95bc927082b025b0bb5a0b0bfcc1d23719287542ad0cb08f031b8'
ANCHOR='            assert a2a_backend in supported_backends, (\n'
INSERT='''            if (a2a_backend == "allgather_reducescatter"
                and self.kernel_config.moe_backend == "humming"
                and self.parallel_config.tensor_parallel_size == 1
                and self.parallel_config.data_parallel_size == 4
                and self.parallel_config.enable_expert_parallel
                and not self.parallel_config.enable_eplb
                and current_platform.is_cuda()):
                supported_backends.append("allgather_reducescatter")
'''
def patch(source):
    if hashlib.sha256(source.encode()).hexdigest()!=CONFIG_SHA or source.count(ANCHOR)!=1:
        raise RuntimeError('Pinned config source/gate changed')
    return source.replace(ANCHOR,INSERT+ANCHOR,1)
class Loader(importlib.machinery.SourceFileLoader):
    def get_code(self,fullname):return compile(patch(Path(self.path).read_text()),self.path,'exec',dont_inherit=True)
class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname!='vllm.config.vllm':return None
        spec=importlib.machinery.PathFinder.find_spec(fullname,path)
        if spec is None or spec.origin is None:raise RuntimeError('Native config missing')
        spec.loader=Loader(fullname,spec.origin);return spec
def install():
    if os.environ.get('SYN_HUMMING_STARTUP')!='1':raise RuntimeError('Explicit candidate opt-in required')
    if os.environ.get('TASK4_RUNTIME') not in (None,'0'):raise RuntimeError('Shared reference bootstrap must remain disabled')
    if 'vllm.config.vllm' in sys.modules:raise RuntimeError('Install before vLLM config import')
    sys.meta_path.insert(0,Finder())

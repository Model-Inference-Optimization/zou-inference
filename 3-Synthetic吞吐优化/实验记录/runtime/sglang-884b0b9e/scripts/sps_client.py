"""Run the pinned upstream SPS profiler without unrelated datasets imports.

HTTP client only. GPU initialization is prohibited in this process. Capacity
guards are compiled unchanged from the same pinned upstream source file.
"""
from pathlib import Path
import ast,hashlib,os,sys
R=Path(__file__).resolve().parents[1]
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['SGLANG_CACHE_DIR']=str(R/'cache/cpu-profiler-client')
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch
def forbidden(*a,**k):raise RuntimeError('GPU forbidden in SPS HTTP client')
torch.cuda._lazy_init=forbidden;torch.cuda.is_available=lambda:False;torch.cuda.device_count=lambda:0
from sglang.benchmark import dspark_sps_profiler as p
from sglang.benchmark.utils import get_tokenizer
source=next((R/'source').glob('*/python/sglang/benchmark/one_batch_server.py'))
expected=(R/'configs/sps-client-source.sha256').read_text().strip()
if hashlib.sha256(source.read_bytes()).hexdigest()!=expected:raise RuntimeError('Pinned profiler guard source changed')
tree=ast.parse(source.read_text());names={'should_skip_due_to_token_capacity','should_skip_due_to_max_running_requests'}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
assert len(nodes)==2
scope={}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(source),'exec'),scope)
p.DEFAULT_TIMEOUT=600  # Exact pinned one_batch_server.DEFAULT_TIMEOUT, not fallback60
p.get_tokenizer=get_tokenizer
p.should_skip_due_to_max_running_requests=scope['should_skip_due_to_max_running_requests']
p.should_skip_due_to_token_capacity=scope['should_skip_due_to_token_capacity']
# The upstream client calls the capacity guard with five positional arguments;
# no optional input_len_list is used, hence no unrelated dataset utility needed.
assert p.should_skip_due_to_max_running_requests(64,64) is False
assert p.should_skip_due_to_token_capacity(64,4100,1024,400000) is False
p.cli_main()

import os,sys
from pathlib import Path
from types import SimpleNamespace as NS
os.environ["TASK3_SM120_C4_FULLTILE"]="0"
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from mixed_prefill_fulltile_research.worker import _host_contract,install_worker,status
from mixed_prefill_fulltile_research.policy import fulltile_eligible
assert install_worker(object())["enabled"] is False
assert status()["enabled"] is False
import torch
def make():
    layer=NS(compress_ratio=4,window_size=128,
        topk_indices_buffer=torch.empty(8192,512,device="meta"),
        swa_cache_layer=NS(bounded_replay=False))
    metadata=NS(num_prefills=2,prefill_left_visible=None,prefill_right_visible=None,
        prefill_query_lens_cpu=torch.tensor([4096,4096]),
        prefill_seq_lens_cpu=torch.tensor([131072,131072]))
    q=torch.empty(8192,64,512,device="meta",dtype=torch.bfloat16)
    cache=torch.empty(1,256,584,device="meta",dtype=torch.uint8)
    return layer,metadata,q,cache
cases=0
layer,m,q,cache=make()
assert fulltile_eligible(_host_contract(layer,q,cache,cache,m));cases+=1
m.prefill_seq_lens_cpu=torch.tensor([4096,131072])
assert not fulltile_eligible(_host_contract(layer,q,cache,cache,m));cases+=1
layer,m,q,cache=make();layer.compress_ratio=128
assert not fulltile_eligible(_host_contract(layer,q,cache,cache,m));cases+=1
layer,m,q,cache=make();layer.swa_cache_layer.bounded_replay=True
assert not fulltile_eligible(_host_contract(layer,q,cache,cache,m));cases+=1
layer,m,q,cache=make();m.prefill_left_visible=object()
assert _host_contract(layer,q,cache,cache,m) is None;cases+=1
layer,m,q,cache=make();q=torch.empty(8193,64,512,device="meta",dtype=torch.bfloat16)
assert not fulltile_eligible(_host_contract(layer,q,cache,cache,m));cases+=1
layer,m,q,cache=make();m.prefill_query_lens_cpu=torch.tensor([4096,3])
assert _host_contract(layer,q,cache,cache,m) is None;cases+=1
layer,m,q,cache=make();m.prefill_query_lens_cpu=m.prefill_query_lens_cpu.to("meta")
assert _host_contract(layer,q,cache,cache,m) is None;cases+=1
print({"cases":cases,"passed":True,"GPU_actions":False,"default_enabled":False})

from pathlib import Path
import os,sys,json,traceback
r=Path(__file__).resolve().parents[1]
os.environ.update(SGLANG_CACHE_DIR=str(r/'cache/cpu'),CUDA_VISIBLE_DEVICES='',CUDA_HOME='/usr/local/cuda-13.0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
os.environ['PATH']='/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin:/usr/local/cuda-13.0/bin:'+os.environ['PATH']
sys.dont_write_bytecode=True
import torch
calls=[]
def forbid(*a,**k):
 calls.append('forbidden');raise RuntimeError('GPU forbidden during CPU validation')
torch.cuda._lazy_init=forbid
torch.cuda.is_available=lambda:False
torch.cuda.device_count=lambda:0
# Unit-test platform facts only. No CUDA context, kernel, model allocation or service.
from sglang.srt import platforms
from sglang.srt.platforms.cuda import CudaSRTPlatform
platforms._current_platform=CudaSRTPlatform()
from sglang.srt.utils import device
device.get_device_memory_capacity=lambda *a,**k:96*1024
device.get_device_capability=lambda *a,**k:(12,0)
device.get_device_sm=lambda *a,**k:120
from sglang.srt.runtime_context import override_platform,_PLATFORM_PROBES
facts={k:False for k in _PLATFORM_PROBES}
facts.update(is_cuda=True,is_sm120=True,is_blackwell=True,has_flashinfer=True,device_sm=120,device_capability=(12,0))
from sglang.srt.server_args import prepare_server_args
args=json.loads((r/'configs/static-tp4-k4-argv.json').read_text())
if '--device' not in args: args+=['--device','cuda']
evidence={'mode':'CPU simulated SM120 platform, CUDA forbidden','args':args,'imports':{}}
for module in ['sglang.srt.entrypoints.http_server','sglang.srt.models.deepseek_v4','sglang.srt.models.deepseek_v4_dspark']:
 try: __import__(module);evidence['imports'][module]='ok'
 except Exception as e:evidence['imports'][module]=repr(e);traceback.print_exc()
try:
 with override_platform(**facts):
  a=prepare_server_args(args)
  a.resolve_once()
  from sglang.srt.arg_groups.model_override_base import resolving_view
  cfg=resolving_view(a)
  names=['model_path','served_model_name','host','port','device','tp_size','pp_size','dp_size','ep_size','attention_backend','dsv4_attn_backend','moe_runner_backend','kv_cache_dtype','max_running_requests','speculative_algorithm','speculative_dspark_block_size','speculative_num_draft_tokens','disable_radix_cache','context_length','chunked_prefill_size','max_prefill_tokens','max_total_tokens','mem_fraction_static','cuda_graph_config']
  evidence['resolve']='ok'
  evidence['config']={k:str(getattr(cfg,k,None)) for k in names}
except Exception as e:
 evidence['resolve']=repr(e);evidence['traceback']=traceback.format_exc();traceback.print_exc()
evidence['forbidden_gpu_calls']=calls
(r/'logs/cpu-compact-plan-validation.json').write_text(json.dumps(evidence,indent=2))
print(json.dumps(evidence,indent=2))

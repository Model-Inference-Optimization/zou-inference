"""Explicit no-microbatch scheduling ablation; no tensor/math replacement."""
from functools import wraps
from hashlib import sha256
import inspect,json,os
from pathlib import Path
_STATE=None
def install():
 global _STATE
 if _STATE is not None:return
 if os.environ.get('TASK4_NO_SPLIT')!='1' or os.environ.get('CUDA_VISIBLE_DEVICES')!='4,5,6,7':raise RuntimeError('Explicit GPU4567 no-split only')
 from vllm.v1.worker.gpu import dp_utils
 original=dp_utils.sync_cudagraph_and_dp_padding
 path=Path(dp_utils.__file__)
 if sha256(path.read_bytes()).hexdigest()!='7e4755b4d6ea47c777dfdd4db1446129bc24872db8e06ad6b18b5a0636eed39f':raise RuntimeError('Original native DP sync drift')
 if original.__globals__ is not vars(dp_utils):raise RuntimeError('Unwrapped native DP sync required')
 sig=inspect.signature(original)
 @wraps(original)
 def disabled(*args,**kwargs):
  bound=sig.bind(*args,**kwargs);bound.apply_defaults();bound.arguments['allow_ubatching']=False
  return original(*bound.args,**bound.kwargs)
 dp_utils.sync_cudagraph_and_dp_padding=disabled
 _STATE=dict(active=True,generation=os.environ['TASK4_LAUNCH_GENERATION'],all_ranks_vote_allow_ubatching=False,collective_unchanged=True,model_math_unchanged=True)
 print('[native-no-split] '+json.dumps(_STATE),flush=True)

from pathlib import Path
import json,traceback,torch
R=Path(__file__).resolve().parents[1];D=R/'results/marlin-repack-probe-002';D.mkdir(exist_ok=False);rec={'passed':False,'stages':[]}
try:
 import vllm._custom_ops as ops
 torch.cuda.set_device(0);torch.cuda.synchronize();rec['stages'].append('context');print('context OK',flush=True)
 w=torch.zeros((4096,2048),dtype=torch.uint8,device='cpu').to('cuda').clone();torch.cuda.synchronize();rec['stages'].append('torchcopy');print('torchcopy OK',flush=True)
 q=w.view(torch.int32).T.contiguous();torch.cuda.synchronize();rec['stages'].append('transpose');print('transpose OK',flush=True)
 p=ops.gptq_marlin_repack(q,size_k=4096,size_n=4096,num_bits=4);torch.cuda.synchronize();rec['stages'].append('nativeRepack');print('repack OK',flush=True)
 rec['passed']=True
except BaseException as e:rec.update(error=str(e),traceback=traceback.format_exc());raise
finally:(D/'summary.json').write_text(json.dumps(rec,indent=2))

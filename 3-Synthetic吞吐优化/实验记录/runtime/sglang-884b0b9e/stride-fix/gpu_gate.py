"""Root-run bounded SM120 gate; never run concurrently with model experiments."""
from pathlib import Path
import argparse,json,os,torch
P=argparse.ArgumentParser();P.add_argument('--output',required=True);A=P.parse_args()
if os.environ.get('CUDA_VISIBLE_DEVICES')!='0':raise RuntimeError('Run on physical GPU0 only after root ownership check')
from sglang.kernels.ops.gemm.fp8_blockwise_gemm import fp8_blockwise_scaled_mm
import sglang.kernels.ops.gemm.fp8_blockwise_gemm as module
assert 'stride-fix' in module.__file__,module.__file__
assert torch.cuda.get_device_capability(0)==(12,0)
torch.manual_seed(71);results=[]
with torch.inference_mode():
 for M in [1,4,16,64,128,320]:
  K,N=4096,1536
  qa=(torch.randn(M,K,device='cuda')*.2).to(torch.float8_e4m3fn)
  qb=(torch.randn(N,K,device='cuda')*.2).to(torch.float8_e4m3fn).T
  sa0=torch.rand(K//128,M,device='cuda')*.05+.01;sa=sa0.T
  sb=torch.rand(K//128,N//128,device='cuda')*.05+.01
  assert sb.stride()==(12,1)
  y=fp8_blockwise_scaled_mm(qa,qb,sa,sb,torch.bfloat16)
  ref=(qa.float()*sa.repeat_interleave(128,1))@(qb.float()*sb.repeat_interleave(128,0).repeat_interleave(128,1))
  # Compare to independently dequantized FP32 blockwise multiplication.
  torch.testing.assert_close(y.float(),ref,rtol=.02,atol=5e-5)
  assert torch.isfinite(y).all()
  rel_l2=float(torch.linalg.vector_norm(y.float()-ref)/torch.linalg.vector_norm(ref));assert rel_l2<.01,rel_l2
  # Exercise graph-safe normalization allocation/copy with the same malformed scale layout.
  s=torch.cuda.Stream();s.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(s):
   for _ in range(2):fp8_blockwise_scaled_mm(qa,qb,sa,sb,torch.bfloat16)
  torch.cuda.current_stream().wait_stream(s)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):gy=fp8_blockwise_scaled_mm(qa,qb,sa,sb,torch.bfloat16)
  graph.replay();torch.cuda.synchronize()
  torch.testing.assert_close(gy,y,rtol=0,atol=0)
  results.append({'M':M,'K':K,'N':N,'finite':True,'max_abs_error':float((y.float()-ref).abs().max()),'graph_replay_exact':True})
Path(A.output).write_text(json.dumps({'passed':True,'module':module.__file__,'cases':results},indent=2));print(json.dumps(results))

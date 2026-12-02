"""One-module, process-local SM120 FP8 scale-layout correction."""
from pathlib import Path
import hashlib,importlib.abc,importlib.util,json,sys
R=Path(__file__).resolve().parent
P=json.loads((R/'pins.json').read_text())
if hashlib.sha256(Path(P['original']).read_bytes()).hexdigest()!=P['original_sha256']:
 raise RuntimeError('SGLang original FP8 module changed')
if hashlib.sha256((R/'fp8_blockwise_gemm.py').read_bytes()).hexdigest()!=P['patched_sha256']:
 raise RuntimeError('SGLang stride overlay changed')
class _ScaleLayoutFinder(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname=='sglang.kernels.ops.gemm.fp8_blockwise_gemm':
   return importlib.util.spec_from_file_location(fullname,R/'fp8_blockwise_gemm.py')
  return None
sys.meta_path.insert(0,_ScaleLayoutFinder())
sys.stderr.write('[sglang-scale-layout] Exact FP8 B-scale layout overlay armed\n')

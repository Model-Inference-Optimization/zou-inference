from pathlib import Path
import ast,hashlib,json,types,torch
R=Path(__file__).resolve().parent
calls=[]
def deny(*a,**k):raise RuntimeError('GPU forbidden during CPU layout validation')
torch.cuda._lazy_init=deny;torch.cuda.is_available=lambda:False
source=(R/'fp8_blockwise_gemm.py').read_text();tree=ast.parse(source)
n=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_fp8_blockwise_scaled_mm_custom_op');n.decorator_list=[]
seen={}
def capture(out,a,b,sa,sb):seen.update(out=out,a=a,b=b,sa=sa,sb=sb)
scope={'torch':torch,'_jit_fp8_blockwise_module':lambda:types.SimpleNamespace(fp8_blockwise_scaled_mm=capture)}
exec(compile(ast.fix_missing_locations(ast.Module(body=[n],type_ignores=[])),str(R/'fp8_blockwise_gemm.py'),'exec'),scope)
fn=scope[n.name]
cases=[]
for rows,cols in [(32,12),(32,1),(1,12),(1,1),(7,9)]:
 base=torch.arange(rows*cols,dtype=torch.float32).view(rows,cols)+0.25
 for kind in ['rowmajor','columnmajor','sliced']:
  if kind=='rowmajor':x=base.clone()
  elif kind=='columnmajor':x=base.T.contiguous().T
  else:
   z=torch.empty(rows*2,cols*2);z[::2,::2]=base;x=z[::2,::2]
  before=x.clone();out=torch.empty(1);a=torch.empty(1);b=torch.empty(1);sa=torch.empty(1)
  fn(out,a,b,sa,x);y=seen['sb']
  assert tuple(y.stride())==(1,rows),(rows,cols,kind,y.stride())
  torch.testing.assert_close(y,base,rtol=0,atol=0);torch.testing.assert_close(x,before,rtol=0,atol=0)
  assert y.dtype==x.dtype and y.shape==x.shape
  assert seen['a'] is a and seen['b'] is b and seen['sa'] is sa and seen['out'] is out
  if tuple(x.stride())==(1,rows):assert y is x
  cases.append({'shape':[rows,cols],'kind':kind,'before_stride':list(x.stride()),'after_stride':list(y.stride()),'exact_values':True})
# Independent dequantized matmul oracle for failing 32x12 scale geometry.
M,K,N=5,4096,1536
g=torch.Generator().manual_seed(17)
a=torch.randint(-8,9,(M,K),generator=g).float();b=torch.randint(-8,9,(K,N),generator=g).float()
sa=torch.rand(M,K//128,generator=g);sb=torch.rand(K//128,N//128,generator=g)
fn(torch.empty(M,N),a,b,sa,sb);fixed=seen['sb']
ref=(a*sa.repeat_interleave(128,1))@(b*sb.repeat_interleave(128,0).repeat_interleave(128,1))
actual=(a*sa.repeat_interleave(128,1))@(b*fixed.repeat_interleave(128,0).repeat_interleave(128,1))
torch.testing.assert_close(actual,ref,rtol=0,atol=0)
result={'passed':True,'layout_cases':cases,'oracle':'independent FP32 block dequantized matmul, exact equality','oracle_shape':[M,K,N],'patch_sha256':hashlib.sha256(source.encode()).hexdigest(),'GPU_calls':0}
(R/'cpu-evidence.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

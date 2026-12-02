"""CPU verification of native V4 packed page extraction and dequantization."""
from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from c64_dspark_context.gpu_gate import packed_v4_rows,decode_packed_v4_rows

def main():
 import torch
 assert not torch.cuda.is_initialized()
 cases=[]
 for bs in (1,4,8,16,32,64,128,256):
  cache=torch.full((5,bs,584),0x5A,dtype=torch.uint8)
  slots=torch.tensor(sorted({bs,bs+min(1,bs-1),2*bs-1,2*bs,3*bs+min(7,bs-1)}),dtype=torch.int64)
  expected=[]
  # CPU scalar independent writer follows exact native C++ addresses.
  flat=cache.view(5,-1)
  for i,slot in enumerate(slots.tolist()):
   block,pos=divmod(slot,bs)
   data=(torch.arange(576,dtype=torch.int32)+i*31).remainder(256).to(torch.uint8)
   scale=torch.tensor([120+i,121+i,122+i,123+i,124+i,125+i,126+i,0],dtype=torch.uint8)
   flat[block,pos*576:(pos+1)*576]=data
   flat[block,bs*576+pos*8:bs*576+(pos+1)*8]=scale
   expected.append(torch.cat([data,scale]))
  rows=packed_v4_rows(torch,cache,slots,bs)
  assert torch.equal(rows,torch.stack(expected))
  assert bool((cache[0]==0x5A).all()) and bool((cache[-1]==0x5A).all())
  # Analytic payload, avoiding arbitrary BF16 bitpatterns/NaNs.
  rows=torch.zeros((3,584),dtype=torch.uint8)
  values=torch.tensor([0.,1.,-2.],dtype=torch.float32)
  for i,v in enumerate(values):
   rows[i,:448]=torch.full((448,),float(v),dtype=torch.float8_e4m3fn).view(torch.uint8)
   rows[i,448:576]=torch.full((64,),float(v)*3,dtype=torch.bfloat16).view(torch.uint8)
   rows[i,576:583]=torch.tensor([127,128,129,126,125,130,131],dtype=torch.uint8)
  decoded=decode_packed_v4_rows(torch,rows)
  expected=[]
  for v in values.tolist():
   expected.append(torch.cat([torch.cat([torch.full((64,),v*2.**(e-127)) for e in [127,128,129,126,125,130,131]]),torch.full((64,),v*3)]))
  assert torch.equal(decoded,torch.stack(expected))
  cases.append(dict(block_size=bs,physical_mapping_exact=True,fp8_bf16_ue8m0_decode_exact=True))
 assert not torch.cuda.is_initialized()
 r=dict(passed=True,cuda_initialized=False,cases=cases,source_sha256=hashlib.sha256(Path(__file__).with_name('gpu_gate.py').read_bytes()).hexdigest(),
        limitation='CPU page layout/decode only; GPU quantization/projection and model not qualified')
 out=Path(__file__).with_name('packed-layout-cpu-evidence-002.json')
 with out.open('x') as f:json.dump(r,f,indent=2)
 print(json.dumps(r,indent=2))
if __name__=='__main__':main()

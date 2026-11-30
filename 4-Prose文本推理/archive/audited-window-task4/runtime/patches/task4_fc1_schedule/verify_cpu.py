import ast,hashlib,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
 m=json.loads((ROOT/'manifest.json').read_text());checks=[]
 def check(name,ok,**details):
  assert ok,(name,details)
  checks.append(dict(name=name,passed=True,**details))
 check('reference_source_pin',hashlib.sha256(Path(m['source']).read_bytes()).hexdigest()==m['source_sha256'])
 check('register_quant_helper_pin',hashlib.sha256(Path(m['helper_source']).read_bytes()).hexdigest()==m['helper_sha256'])
 for name,sha in {**m['variants'],**m['gate_sources']}.items():
  f=ROOT/name;check('source_pin_'+name,hashlib.sha256(f.read_bytes()).hexdigest()==sha)
  if f.suffix=='.py':ast.parse(f.read_text())
 row_tests=0;fragment_bytes=0
 for rows in (16,64):
  old={};new={}
  for row in range(rows):
   for vec in range(4):
    for byte in range(16):
     ident=(row,vec,byte)
     oa=row*128+(vec^(row&7))*16+byte
     na=row*64+(vec^(row&3))*16+byte
     assert 0<=na<rows*64
     assert oa not in old and na not in new
     old[oa]=ident;new[na]=ident;row_tests+=1
  check('compact_dense_no_holes_M'+str(rows),len(new)==rows*64)
  for blk in range(rows//16):
   for kb in range(2):
    for lane in range(32):
     q=lane>>2;c=lane&3
     for upper in (0,1):
      oldvec=(kb*2+(c>>1))^q
      newvec=(kb*2+(c>>1))^(q&3)
      ob=blk*16*128+q*128+oldvec*16+(c&1)*8+upper*8*128
      nb=blk*16*64+q*64+newvec*16+(c&1)*8+upper*8*64
      for j in range(8):
       assert old[ob+j]==new[nb+j],(rows,blk,kb,lane,upper,j)
       fragment_bytes+=1
  check('fragment_exact_M'+str(rows),True)
 banks=[]
 for kb in range(2):
  rec=dict(kb=kb)
  for label,stride,mask in [('reference',128,7),('compact',64,3)]:
   b=[]
   for lane in range(32):
    q=lane>>2;c=lane&3
    addr=q*stride+((kb*2+c//2)^(q&mask))*16+(c&1)*8
    b.extend((addr//4+j)%32 for j in (0,1))
   counts=Counter(b);rec[label]=dict(max_words_per_bank=max(counts.values()),histogram=sorted(counts.values()))
  check('bank_distribution_k'+str(kb),rec['reference']==rec['compact']);banks.append(rec)
 resources=[]
 for M in (16,64):
  old_stage=M*128+M*4+2*(128*64//2)+2*((128//8)*8*4)
  new_stage=M*64+M*4+2*(128*64//2)+2*((128//8)*8*4)
  resources.append(dict(compute_M=M,reference_stage_bytes=old_stage,compact_stage_bytes=new_stage,
    reference_shared_bytes=2*old_stage,compact_shared_bytes=2*new_stage,
    saved_bytes=2*(old_stage-new_stage),target_cta3_total=6*new_stage))
 gate=(ROOT/'gate_gpu.py').read_text()
 check('mixed_Bscale_gate_exists',"name=='mixed_bscale'" in gate)
 check('model_clamp_preserved','clamp_active' in gate and 'swiglu_limit' in gate)
 for name in m['variants']:
  txt=(ROOT/name).read_text()
  check('compact_layout_'+name,'self.task4_a_row_bytes' in txt and 'self.task4_a_swizzle_mask' in txt)
  check('target_branch_'+name,'64 if self.task3_register_epilogue else 128' in txt)
  check('register_quant_import_'+name,'from materialized_fc1_regquant_20261115.register_quant import' in txt)
 result=dict(status='CPU_passed_GPU_not_run',address_bytes_tested=row_tests,fragment_bytes_tested=fragment_bytes,
   resources=resources,bank_analysis=banks,checks=checks,active=False,GPU_launched=False,performance_claim=None,
   limitation='Bank histogram is CPU address arithmetic, not measured hardware bank conflicts or occupancy.')
 (ROOT/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps({k:v for k,v in result.items() if k!='checks'},indent=2))
if __name__=='__main__':main()

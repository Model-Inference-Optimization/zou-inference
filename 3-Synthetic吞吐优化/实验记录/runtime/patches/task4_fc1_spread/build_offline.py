"""Generate CPU/offline-only exact E2M1 expansion candidates and inspect SM120 code."""
from pathlib import Path
import hashlib,json,re,subprocess
ROOT=Path(__file__).resolve().parent
PTXAS=Path("/usr/local/cuda/bin/ptxas")
DISASM=Path("/usr/local/cuda/bin/nvdisasm")
REF=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x/_lib/intrinsics.py")
VARIANTS={
"reference6": """shl.b32 s, x, 2;
shr.u32 t, x, 2;
prmt.b32 lo, s, t, 0x5140;
prmt.b32 hi, s, t, 0x7362;
and.b32 lo, lo, 0x3c3c3c3c;
and.b32 hi, hi, 0x3c3c3c3c;""",
"mask_before6": """and.b32 s, x, 0x0f0f0f0f;
and.b32 t, x, 0xf0f0f0f0;
shl.b32 s, s, 2;
shr.u32 t, t, 2;
prmt.b32 lo, s, t, 0x5140;
prmt.b32 hi, s, t, 0x7362;""",
"bfi16": """bfe.u32 lo, x, 0, 4;
bfe.u32 s, x, 4, 4;
bfi.b32 lo, s, lo, 8, 4;
bfe.u32 s, x, 8, 4;
bfi.b32 lo, s, lo, 16, 4;
bfe.u32 s, x, 12, 4;
bfi.b32 lo, s, lo, 24, 4;
shl.b32 lo, lo, 2;
bfe.u32 hi, x, 16, 4;
bfe.u32 s, x, 20, 4;
bfi.b32 hi, s, hi, 8, 4;
bfe.u32 s, x, 24, 4;
bfi.b32 hi, s, hi, 16, 4;
bfe.u32 s, x, 28, 4;
bfi.b32 hi, s, hi, 24, 4;
shl.b32 hi, hi, 2;""",
"shift64": """mov.b64 z, {x, 0};
shl.b64 z, z, 16;
or.b64 z, z, x64;
and.b64 z, z, 0x0000ffff0000ffff;
shl.b64 w, z, 8;
or.b64 z, z, w;
and.b64 z, z, 0x00ff00ff00ff00ff;
shl.b64 w, z, 4;
or.b64 z, z, w;
and.b64 z, z, 0x0f0f0f0f0f0f0f0f;
shl.b64 z, z, 2;
mov.b64 {lo, hi}, z;""",
}
def build():
 assert hashlib.sha256(REF.read_bytes()).hexdigest()=="7b9a28dd3a4f6339c8fa9c15cdc327b8de23802f4b529cc8aded9b65f97f8e3b","reference source changed"
 manifest={"scope":"offline PTX assembly/disassembly only; no CUDA driver load or GPU execution", "reference_path":str(REF),"reference_sha256":hashlib.sha256(REF.read_bytes()).hexdigest(),"toolchain":{str(t):{"sha256":hashlib.sha256(t.read_bytes()).hexdigest(),"version":subprocess.check_output([str(t),"--version"],text=True)} for t in (PTXAS,DISASM)},"variants":{}}
 for name,body in VARIANTS.items():
  ptx=""".version 9.0
.target sm_120
.address_size 64
.visible .entry spread(.param .u64 inp, .param .u64 out) {
.reg .b32 x,s,t,lo,hi;
.reg .b64 a,b,z,w,x64;
ld.param.u64 a,[inp];
ld.param.u64 b,[out];
ld.global.u32 x,[a];
mov.b64 x64,{x,0};
"""+body+"\nst.global.v2.u32 [b],{lo,hi};\nret;\n}\n"
  f=ROOT/(name+".ptx");f.write_text(ptx);obj=ROOT/(name+".cubin")
  proc=subprocess.run([str(PTXAS),"-arch=sm_120","-O3","-v",str(f),"-o",str(obj)],capture_output=True,text=True)
  row={"ptx_sha256":hashlib.sha256(f.read_bytes()).hexdigest(),"assembler_exit":proc.returncode,"assembler_output":proc.stdout+proc.stderr}
  if proc.returncode==0:
   sass=subprocess.check_output([str(DISASM),str(obj)],text=True);(ROOT/(name+".sass")).write_text(sass)
   inst=[m.group(1) for l in sass.splitlines() if (m:=re.search(r"/\*[0-9a-f]+\*/\s+(.*?);",l))]
   semantic=[i for i in inst if not i.startswith(("NOP","BRA"))]
   arithmetic=[i for i in semantic if i.startswith(("IMAD","SHF","PRMT","LOP3","SGXT","IADD3"))]
   row.update(semantic_instruction_count=len(semantic),arithmetic_instruction_count=len(arithmetic),arithmetic_instructions=arithmetic,cubin_sha256=hashlib.sha256(obj.read_bytes()).hexdigest(),instructions=inst,instruction_count=len(inst))
  manifest["variants"][name]=row
 (ROOT/"offline-codegen.json").write_text(json.dumps(manifest,indent=2)+"\n")
 print(json.dumps({k:{a:b for a,b in v.items() if a in ("assembler_exit","instruction_count","assembler_output")} for k,v in manifest["variants"].items()},indent=2))
if __name__=="__main__":build()

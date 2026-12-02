"""Exhaustive local bit domains; no torch/cutlass/CUDA imports."""
from pathlib import Path
import hashlib,itertools,json,random,re,time
from scalar import direct,prmt,CANDIDATES,MASK32
from build_offline import VARIANTS,REF
ROOT=Path(__file__).resolve().parent

def interpret(body,x):
    """Execute the actual candidate PTX integer bodies using CPU semantics."""
    regs={"x":x&MASK32,"x64":x&MASK32}
    def value(s):
        s=s.strip()
        return regs[s] if s in regs else int(s,0)
    for line in body.splitlines():
        op,arg=line.strip().removesuffix(";").split(None,1)
        if arg.startswith("{"):
            lhs,source=arg.split("}",1);lo,hi=lhs[1:].split(",");v=value(source.strip().removeprefix(","));regs[lo.strip()]=v&MASK32;regs[hi.strip()]=v>>32;continue
        dst,*args=[s.strip() for s in arg.split(",")]
        if op=="mov.b64" and args[0].startswith("{"):
            a=args[0][1:];b=args[1].removesuffix("}");v=value(a)|(value(b)<<32)
        else:
            vals=[value(a) for a in args]
            if op.startswith("shl."):v=vals[0]<<vals[1]
            elif op.startswith("shr."):v=vals[0]>>vals[1]
            elif op.startswith("and."):v=vals[0]&vals[1]
            elif op.startswith("or."):v=vals[0]|vals[1]
            elif op=="prmt.b32":v=prmt(*vals)
            elif op=="bfe.u32":v=(vals[0]>>vals[1])&((1<<vals[2])-1)
            elif op=="bfi.b32":
                a,b,pos,n=vals;mask=((1<<n)-1)<<pos;v=(b&~mask)|((a<<pos)&mask)
            else:raise ValueError(op)
        regs[dst]=v&((1<<(64 if ".b64" in op else 32))-1)
    return regs["lo"],regs["hi"]

def run():
    start=time.monotonic();counts={"bit_basis":0,"exhaustive_two_bytes":0,"all_nibble_pairs":0,"nibble_basis":0,"patterns_and_random":0}
    assert hashlib.sha256(REF.read_bytes()).hexdigest()=="7b9a28dd3a4f6339c8fa9c15cdc327b8de23802f4b529cc8aded9b65f97f8e3b","reference source changed"
    reftext=REF.read_text();a=reftext.index("def e2m1x8_to_qmma_e2m1x8(");b=reftext.index("\n@dsl_user_op",a)
    fragment=reftext[a:b]
    for instruction in VARIANTS["reference6"].splitlines():
        normalized=instruction.replace("lo","$0").replace("hi","$1").replace(", x,",", $2,")
        assert normalized.lower() in fragment.lower(),("reference mismatch",normalized)
    def check(x,ptx=False):
        expected=direct(x)
        for name,fn in CANDIDATES.items():
            got=fn(x)
            if got!=expected:raise AssertionError((name,hex(x),expected,got))
            if ptx:
                got=interpret(VARIANTS[name],x)
                if got!=expected:raise AssertionError(("PTX",name,hex(x),expected,got))
    for x in [0]+[1<<j for j in range(32)]:check(x,True);counts["bit_basis"]+=1
    for p,q in itertools.combinations(range(4),2):
        for pair in range(65536):
            x=((pair&255)<<(8*p))|((pair>>8)<<(8*q));check(x);counts["exhaustive_two_bytes"]+=1
    for p,q in itertools.combinations(range(8),2):
        for pair in range(256):
            check(((pair&15)<<(4*p))|((pair>>4)<<(4*q)),True);counts["all_nibble_pairs"]+=1
    for p in range(8):
        for v in range(16):check(v<<(4*p),True);counts["nibble_basis"]+=1
    rng=random.Random(20261121)
    patterns=[0,0xffffffff,0x01234567,0x89abcdef,0x76543210,0xfedcba98,0x55555555,0xaaaaaaaa,0x0000ffff,0xffff0000]+[rng.getrandbits(32) for _ in range(20000)]
    for x in patterns:check(x,True);counts["patterns_and_random"]+=1
    result={"status":"passed","gpu_execution":False,"reference_path":str(REF),"reference_sha256":hashlib.sha256(REF.read_bytes()).hexdigest(),"checked_variants":list(CANDIDATES),"case_counts":counts,"total_inputs":sum(counts.values()),"actual_ptx_bodies_interpreted_for_nibble_pairs_basis_and_random":True,"all_u32_proof":"Each actual PTX body uses only constant bit routing, constant masks, OR and BFI overwrite, with no dynamic bit selectors or carries. Each output bit is therefore an OR of a fixed subset of input bits. Zero and all 32 one-hot inputs match the direct map, proving each subset is the required singleton or empty for every u32. PRMT selectors are <8, so no sign replication occurs.","elapsed_seconds":time.monotonic()-start}
    (ROOT/"cpu-evidence.json").write_text(json.dumps(result,indent=2)+"\n");print(json.dumps(result,indent=2))
if __name__=="__main__":run()

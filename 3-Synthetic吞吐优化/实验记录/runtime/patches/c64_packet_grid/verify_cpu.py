"""CPU-only wrapper/ABI gate. Does not import torch, CUDA, vLLM or b12x."""
from pathlib import Path
import ast, hashlib, importlib.util, json, sys

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("_c64_packet_grid_cpu",HERE/"runtime.py")
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)
root = HERE.parent/"packed_fp8_transport_research/fused"
pins = r.verify_sources(root)
abi = r.verify_runtime_grid_abi(root)
sentinel = object()
calls = []
capture = [True]
parent_ctas = [376]
reports = []
def native(*args,**kwargs):
    calls.append((args,kwargs.copy()))
    return sentinel,parent_ctas[0]
base = dict(topk_ids_dtype="int32",fast_math=True,mac_override=376,activation="silu",
            quant_mode="w4a8_mx",w4a8_repacked=True,w4a8_n64_repacked=False,
            nvfp4_materialize_intermediate=False,direct_routing=False,external_route_plan=False,
            deterministic_output=False,trellis_bits=0,trellis_intermediate_hadamard=False)
count = 0
for cap in r.CAPS:
    resolve = r.with_capture_cap(native,lambda:capture[0],reports.append,cap)
    assert resolve.__wrapped__ is native
    for row in sorted(r.ROWS):
        for tile in (16,32):
            for dtype in ("int32","int64"):
                kw = dict(base,planned_num_tokens=row,planned_tile_m=tile,topk_ids_dtype=dtype)
                original_kw = kw.copy()
                args = (64,row,4096,2048,6,99999)
                out = resolve(*args,**kw)
                assert out[0] is sentinel and out[1]==cap
                assert calls[-1]==(args,original_kw) and kw==original_kw
                count += 1
    # Eager paths and unsupported shape/representation must preserve exact result.
    kw = dict(base,planned_num_tokens=320,planned_tile_m=16)
    args = [64,320,4096,2048,6,99999]
    cases = []
    for i,value in ((0,63),(1,127),(1,400),(2,2048),(3,1024),(4,8)):
        changed = args.copy();changed[i]=value
        cases.append((changed,kw.copy()))
    for k,value in [("planned_num_tokens",319),("planned_tile_m",64),
        ("activation","gelu"),("quant_mode","nvfp4"),("w4a8_repacked",False),
        ("w4a8_n64_repacked",True),("nvfp4_materialize_intermediate",True),
        ("direct_routing",True),("external_route_plan",True),("deterministic_output",True),
        ("trellis_bits",2),("trellis_intermediate_hadamard",True),("mac_override",188)]:
        cases.append((args.copy(),dict(kw,**{k:value})))
    for changed,opts in cases:
        out=resolve(*changed,**opts)
        assert out[0] is sentinel and out[1]==376
        assert calls[-1]==(tuple(changed),opts)
        count += 1
    for ctas in (1,188,256,320,375,377):
        parent_ctas[0]=ctas
        out=resolve(*args,**kw)
        assert out[0] is sentinel and out[1]==ctas
        count += 1
    parent_ctas[0]=376
    capture[0]=False
    out=resolve(*args,**kw)
    assert out[0] is sentinel and out[1]==376
    capture[0]=True
    count += 1
for bad in (None,True,False,0,187,189,255,257,319,321,375,376,377,"188"):
    try:r.with_capture_cap(native,lambda:True,reports.append,bad)
    except ValueError:pass
    else:raise AssertionError("invalid cap accepted:"+str(bad))
def failing(*a,**k):raise RuntimeError("original resolver failure")
try:r.with_capture_cap(failing,lambda:True,reports.append,188)(1,2,3,4,5,6)
except RuntimeError as exc:assert str(exc)=="original resolver failure"
else:raise AssertionError("native failure swallowed")
# A repeat capture resolves the same kernel/CTA but emits no duplicate shape report.
reports.clear()
resolve=r.with_capture_cap(native,lambda:True,reports.append,188)
kw=dict(base,planned_num_tokens=320,planned_tile_m=16)
resolve(64,320,4096,2048,6,99999,**kw)
resolve(64,320,4096,2048,6,99999,**kw)
assert len(reports)==1 and reports[0]["selected_ctas"]==188
# Actual extension calls parent before installing the narrow wrapper.
tree=ast.parse((HERE/"extension.py").read_text())
cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
assert ast.unparse(cls.bases[0])=="BalancedK4PacketWorkerExtension"
init=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="init_worker_extension")
text=ast.unparse(init)
assert text.index("super().init_worker_extension()")<text.index("install(self)")
forbidden = [name for name in sys.modules if name.split(".")[0] in ("torch","vllm","b12x","cuda","cutlass")]
assert not forbidden,forbidden
result=dict(passed=True,scope="CPU wrapper and real pinned-source ABI only",
            cuda_initialized=False,GPU_numerical_qualified=False,
            cases=count,allowed_caps=r.CAPS,selected_rows=sorted(r.ROWS),source_pins=pins,
            runtime_abi=abi,extension_parent_before_install=True,
            source_hashes={n:hashlib.sha256((HERE/n).read_bytes()).hexdigest()
                           for n in ("runtime.py","extension.py","verify_cpu.py")})
out=HERE/"cpu-evidence.json"
with out.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
print(json.dumps(result,indent=2))

"""Check fulltile attention on independent streams, including graph fork/join."""
import os,sys,json,math,time,argparse
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"runtime/patches"))
sys.path.insert(0,str(ROOT/"runtime/patches/mixed_prefill_fulltile_research"))
from probe_padding_gpu_v2 import pack,metrics
from fulltile_streams_research.runner_pool import StreamRunnerPool
from flashinfer.mla import SparseMLASm120Wrapper
ap=argparse.ArgumentParser();ap.add_argument("--output",required=True)
args=ap.parse_args()
if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("4","5","6","7"):
    raise RuntimeError("Only one allowed physical task3 GPU")
torch.manual_seed(73)
device=torch.device("cuda:0");pool=StreamRunnerPool();owner=object()
streams=[torch.cuda.Stream(device=device),torch.cuda.Stream(device=device)]
main,_=pack(8192,256,device);extra,_=pack(32768,64,device)
cases=[]
for lane,rows in enumerate((129,1024)):
    q=torch.randn(rows,64,512,device=device,dtype=torch.bfloat16)*0.3
    tid=torch.arange(rows,device=device)
    idx=(tid[:,None]+torch.arange(128,device=device)[None,:]).to(torch.int32)
    ei=((tid[:,None]*17+torch.arange(512,device=device)[None,:]*61)%32768).to(torch.int32)
    idx[0]=-1;ei[0]=-1;ei[-1,::7]=-1
    sink=torch.linspace(-1,1,64,device=device)
    out=torch.empty_like(q);reference=torch.empty_like(q)
    stream=streams[lane]
    runner=pool.get(owner,str(device),int(stream.cuda_stream),
        lambda:SparseMLASm120Wrapper(device=device))
    masked=SparseMLASm120Wrapper(device=device)
    ml=(idx>=0).sum(-1).to(torch.int32)
    el=(ei>=0).sum(-1).to(torch.int32)
    # Valid entries with holes still need full top-k traversal; do not truncate.
    ml.fill_(128);el.fill_(512);ml[0]=0;el[0]=0
    cases.append(dict(q=q,idx=idx,ei=ei,sink=sink,out=out,ref=reference,
        runner=runner,masked=masked,ml=ml,el=el,stream=stream,rows=rows))
def execute(c,masked=False):
    (c["masked"] if masked else c["runner"]).run(
        c["q"],main,c["idx"],c["ref"] if masked else c["out"],
        1/math.sqrt(512),attn_sink=c["sink"],extra_kv_cache=extra,
        extra_indices=c["ei"],**({"topk_length":c["ml"],
        "extra_topk_length":c["el"]} if masked else {}))
caller=torch.cuda.current_stream()
for c in cases:
    c["stream"].wait_stream(caller)
    with torch.cuda.stream(c["stream"]):
        for _ in range(2):execute(c)
    execute(c,True)
torch.cuda.synchronize()
def overlap():
    caller=torch.cuda.current_stream()
    ready=torch.cuda.Event();ready.record()
    done=[]
    for c in cases:
        event=torch.cuda.Event()
        with torch.cuda.stream(c["stream"]):
            c["stream"].wait_event(ready);execute(c);event.record()
        done.append(event)
    for event in done:caller.wait_event(event)
results=[]
for repetition in range(4):
    for c in cases:
        c["q"].copy_(torch.randn_like(c["q"])*0.3)
        execute(c,True)
    overlap();torch.cuda.synchronize()
    results.append({"mode":"eager","round":repetition,
        "checks":[metrics(c["out"],c["ref"]) for c in cases]})
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):overlap()
for repetition in range(3):
    for c in cases:
        c["q"].copy_(torch.randn_like(c["q"])*0.3)
        execute(c,True)
    graph.replay();torch.cuda.synchronize()
    results.append({"mode":"graph","round":repetition,
        "checks":[metrics(c["out"],c["ref"]) for c in cases]})
data={"passed":all(m["passed"] for r in results for m in r["checks"]),
    "rows":[c["rows"] for c in cases],"results":results,"pool":pool.snapshot(),
    "visible_gpu":os.environ["CUDA_VISIBLE_DEVICES"],"time":time.time(),
    "independent_runners":cases[0]["runner"] is not cases[1]["runner"],
    "empty_rows_zero":all(bool((c["out"][0]==0).all()) for c in cases),
    "full_model_qualified":False}
data["passed"] &= data["independent_runners"] and data["empty_rows_zero"]
Path(args.output).write_text(json.dumps(data,indent=2)+"\n")
print(json.dumps(data),flush=True)
if not data["passed"]:raise SystemExit(2)

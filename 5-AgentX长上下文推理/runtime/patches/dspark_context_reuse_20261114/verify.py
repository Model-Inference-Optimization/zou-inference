#!/usr/bin/env python3
"""Compare the actual native context-store body to fixed-storage concatenate."""
from pathlib import Path
from types import SimpleNamespace
import argparse,ast,hashlib,json,os,sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dspark_context_reuse_20261114.overlay import AuxContextReuse
ROOT=Path('/home/zoujiarui/aiinfra/task4')
SOURCE=ROOT/'runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/v1/worker/gpu/spec_decode/dflash/speculator.py'

def native_method():
    source=SOURCE.read_text();tree=ast.parse(source)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='DFlashSpeculator')
    node=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_store_hidden_states')
    ns={'torch':torch};exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(SOURCE),'exec'),ns)
    return ns['_store_hidden_states'],hashlib.sha256(source.encode()).hexdigest()

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--device-index',type=int,default=0);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.gpu:
        visible={int(s) for s in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if s.isdigit()}
        if not visible or not visible<={4,5,6,7}:raise RuntimeError('Set allowed physical GPUs4-7 explicitly')
        torch.cuda.set_device(a.device_index);device=torch.device('cuda',a.device_index)
    else:assert not torch.cuda.is_initialized();device=torch.device('cpu')
    a.output_dir.mkdir(exist_ok=False,parents=True)
    native,sha=native_method();overlay=AuxContextReuse(min_rows=1,max_cached_bytes=512*1024**2)
    candidate=overlay.wrap(native,lambda obj:True)
    ncases=(1,128,1137,4220,8056,8192) if a.gpu else (1,3,17,65,128)
    width=4096 if a.gpu else 16;layers=4;outdim=64 if a.gpu else 7;maxrows=8192 if a.gpu else 128
    torch.manual_seed(731)
    weight=torch.randn(outdim,width*layers,dtype=torch.bfloat16,device=device)
    model=SimpleNamespace(combine_hidden_states=lambda x:torch.nn.functional.linear(x,weight))
    def obj():return SimpleNamespace(_aux_staging=torch.empty(128,width*layers,dtype=torch.bfloat16,device=device),hidden_states=torch.empty(maxrows,outdim,dtype=torch.bfloat16,device=device),model=model,max_num_tokens=maxrows)
    reference=obj();pooled=obj();cases=[]
    for n in ncases:
      for graph_rows in sorted({0,min(n,32),min(n,128)}):
        aux=[torch.randn(n,width,dtype=torch.bfloat16,device=device) for _ in range(layers)]
        seed=torch.randn(maxrows,outdim,dtype=torch.bfloat16,device=device);stage_seed=torch.randn(128,width*layers,dtype=torch.bfloat16,device=device)
        reference.hidden_states.copy_(seed);pooled.hidden_states.copy_(seed)
        reference._aux_staging.copy_(stage_seed);pooled._aux_staging.copy_(stage_seed)
        with torch.inference_mode():
            native(reference,n,seed,aux,graph_rows)
            candidate(pooled,n,seed,aux,graph_rows)
        if a.gpu:torch.cuda.synchronize(device)
        equal=torch.equal(reference.hidden_states,pooled.hidden_states) and torch.equal(reference._aux_staging,pooled._aux_staging)
        assert equal,(n,graph_rows)
        cases.append({'rows':n,'graph_rows':graph_rows,'entire_hidden_and_staging_bitwise_equal':equal})
    if a.gpu:
        n=128;aux=[torch.randn(n,width,dtype=torch.bfloat16,device=device) for _ in range(layers)]
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream),torch.inference_mode():native(pooled,n,pooled.hidden_states,aux,0)
        stream.synchronize();graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph),torch.inference_mode():candidate(pooled,n,pooled.hidden_states,aux,0)
        graph.replay();torch.cuda.synchronize()
        assert overlay.status()['counters']['capture_compile_bypass']>=1
    assert overlay.status()['counters']['pooled']>0 and overlay.status()['pool']['reuses']>0
    assert overlay.status()['pool']['active_leases']==0
    result={'passed':True,'gpu_gate':a.gpu,'cuda_initialized':torch.cuda.is_initialized(),'native_source_sha256':sha,'cases':cases,'overlay':overlay.status(),'limitation':'Native context-store body and exact concat/linear math are covered; model throughput requires a formal run.'}
    with (a.output_dir/'evidence.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps({'passed':True,'cases':len(cases),'evidence':str(a.output_dir/'evidence.json'),'overlay':overlay.status()},indent=2))

if __name__=='__main__':main()

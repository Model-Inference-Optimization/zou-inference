"""Check native source transformation and aux/final lifetime on CPU only."""
from __future__ import annotations
import argparse,ast,hashlib,json,os
from pathlib import Path
from types import SimpleNamespace
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch
from mhc_aux_fusion_20261114.overlay import transformed_source,verify_sources,HERE

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output-dir',required=True);args=ap.parse_args()
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    native,candidate=transformed_source()
    n=ast.parse(candidate).body[0]
    branch=next(x for x in ast.walk(n) if isinstance(x,ast.If) and ast.unparse(x.test)=='idx + 1 in self.aux_hidden_state_layers')
    refnode=next(x for x in ast.walk(ast.parse(native)) if isinstance(x,ast.If) and ast.unparse(x.test)=='idx + 1 in self.aux_hidden_state_layers')
    def fragment(node):
        f=ast.FunctionDef(name='run',args=ast.arguments(posonlyargs=[],args=[ast.arg(arg=a) for a in ('self','idx','hidden_states','residual','post_mix','res_mix')],kwonlyargs=[],kw_defaults=[],defaults=[]),body=[ast.Assign(targets=[ast.Name(id='aux_hidden_states',ctx=ast.Store())],value=ast.List(elts=[],ctx=ast.Load())),ast.Assign(targets=[ast.Name(id='final_aux_recon',ctx=ast.Store())],value=ast.Constant(value=None)),node,ast.Return(value=ast.Tuple(elts=[ast.Name(id='aux_hidden_states',ctx=ast.Load()),ast.Name(id='final_aux_recon',ctx=ast.Load())],ctx=ast.Load()))],decorator_list=[])
        module=ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[]));scope={}
        exec(compile(module,'<actual-aux-block>','exec'),namespace,scope);return scope['run']
    calls=[]
    def reconstruction(x,r,p,c):
        z=p.float()*x[:,None,:].float()
        for k in range(4):z=z+c[:,k,:,None]*r[:,k:k+1,:].float()
        return z.to(torch.bfloat16)
    def mean_only(x,r,p,c):calls.append(int(x.shape[0]));return reconstruction(x,r,p,c).mean(dim=1)
    namespace={'mhc_post_tilelang':reconstruction,'_task3_mhc_aux_mean_20261114':mean_only}
    ref=fragment(refnode);test=fragment(branch);cases=[]
    torch.manual_seed(301)
    for rows in (1,33,256,1137):
        h=64;x=torch.randn(rows,h).to(torch.bfloat16);r=torch.randn(rows,4,h).to(torch.bfloat16)
        p=torch.rand(rows,4,1);c=torch.rand(rows,4,4)
        self=SimpleNamespace(end_layer=43,aux_hidden_state_layers=(40,41,42),use_sequence_parallel=False)
        for idx in (38,39,40,41,42):
            self.aux_hidden_state_layers=(40,41,43) if idx==42 else (40,41,42)
            a,ar=ref(self,idx,x,r,p,c);before=len(calls);b,br=test(self,idx,x,r,p,c)
            assert len(a)==len(b) and all(torch.equal(u,v) for u,v in zip(a,b))
            isfinal=idx+1==self.end_layer and bool(a)
            if isfinal:assert torch.equal(ar,br) and len(calls)==before
            elif a:assert br is None and len(calls)==before+1
            else:assert br is None and len(calls)==before
            cases.append({'rows':rows,'layer':idx+1,'captured':bool(a),'final_native':isfinal,'passed':True})
    assert not torch.cuda.is_initialized()
    report={'passed':True,'cuda_initialized':torch.cuda.is_initialized(),'cases':cases,'source_pins':verify_sources(),'files':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},'GPU_qualified':False}
    d=Path(args.output_dir);d.mkdir(parents=True,exist_ok=True);(d/'evidence.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':True,'cases':len(cases),'cuda_initialized':False,'output':str(d/'evidence.json')}))
if __name__=='__main__':main()

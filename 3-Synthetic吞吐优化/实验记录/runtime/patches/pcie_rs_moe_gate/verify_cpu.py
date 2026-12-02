"""Meaningful CPU preparation contract. No torch/CUDA import or execution."""
import ast, hashlib, importlib.util, json, sys, types
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent
    sys.dont_write_bytecode=True
    class Block:
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in ('torch','vllm','flashinfer','cuda'):
                raise AssertionError('GPU import during CPU gate: '+fullname)
    blocker=Block();sys.meta_path.insert(0,blocker)
    spec=importlib.util.spec_from_file_location('_pcie_moe_cpu',here/'gate.py')
    gate=importlib.util.module_from_spec(spec);spec.loader.exec_module(gate)
    checks=0
    assert gate.PROJECT_LIMITS=={'relative_l2':.03,'cosine':.999}
    expected=json.loads((here/'source-manifest.json').read_text())['sources']
    assert gate.source_manifest()==expected
    for p in here.glob('*.py'):ast.parse(p.read_text());compile(p.read_text(),str(p),'exec');checks+=1
    valid={'CUDA_VISIBLE_DEVICES':'0,1,2,3','WORLD_SIZE':'4','LOCAL_WORLD_SIZE':'4'}
    args=gate.parse(['--run-gpu','--output-dir',str(gate.B/'results/cpu-not-created')])
    gate.validate(args,valid);checks+=1
    for key,value in [('CUDA_VISIBLE_DEVICES','4,5,6,7'),('CUDA_VISIBLE_DEVICES','0,1,2,3,4'),('WORLD_SIZE','8'),('LOCAL_WORLD_SIZE','2'),('TRITON_INTERPRET','1')]:
        env=dict(valid);env[key]=value
        try:gate.validate(args,env)
        except ValueError:checks+=1
        else:raise AssertionError('invalid GPU contract accepted')
    for options in [('--local-rows','80'),('--repeats','2'),('--input-groups','1'),('--output-dir','/tmp/notallowed'),('--output-dir',str(gate.B/'results/../outside'))]:
        bad=gate.parse(['--run-gpu','--output-dir',str(gate.B/'results/cpu-not-created'),*options])
        try:gate.validate(bad,valid)
        except ValueError:checks+=1
        else:raise AssertionError('invalid run contract accepted')
    # Execute the actual nested candidate class with inert tensor/collective surfaces.
    tree=ast.parse((here/'gate.py').read_text())
    cls=next(n for n in ast.walk(tree) if isinstance(n,ast.ClassDef) and n.name=='RealPartialChain')
    class Tensor:
        counter=100
        def __init__(self,name):self.name=name;Tensor.counter+=1;self.pointer=Tensor.counter
        def clone(self):return Tensor(self.name+'-clone')
        def data_ptr(self):return self.pointer
    class Cuda:
        capture=False
        def is_current_stream_capturing(self):return self.capture
    cuda=Cuda()
    t=types.SimpleNamespace(cuda=cuda,bfloat16='BF16',empty=lambda *a,**kw:Tensor('output'))
    class Base:
        def __init__(self,*a,**kw):self.counts=(80,)*4
        def run(self,kind,inputs):
            self.original={'partial':[Tensor('lane0-partial'),Tensor('lane1-partial')],'output':[Tensor('native0'),Tensor('native1')]}
            return self.original
    class Workspace:
        def __init__(self):self.calls=[]
        def reduce_scatter(self,inp,*,out,config):self.calls.append((inp,out,config));return out
    workspaces=[Workspace(),Workspace()]
    ns={'g':types.SimpleNamespace(GateChain=Base),'t':t,'rank':0,'device':'CPU-inert','workspaces':workspaces}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[])),'<actual-candidate-class>','exec'),ns)
    chain=ns['RealPartialChain']()
    assert len({x.data_ptr() for v in chain.candidate_buffers.values() for x in v})==4
    for capture in (False,True,False,True):
        cuda.capture=capture
        for tactic in (('one_pack',8,256),('cyclic',8,256)):
            chain.tactic=tactic
            result=chain.run('fused',[])
            domain='graph' if capture else 'eager'
            for lane in range(2):
                inp,out,config=workspaces[lane].calls[-1]
                assert inp is result['partial'][lane]
                assert out is chain.candidate_buffers[domain][lane]
                assert config==tactic
                assert result['candidate'][lane] is not out
                assert result['candidate_ptrs'][lane]==out.data_ptr()
                checks+=5
    # Source contract preserves original AG/MoE and native finalize rather than reimplementing them.
    assert any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='run' and isinstance(n.func.value,ast.Call) and getattr(n.func.value.func,'id',None)=='super' for n in ast.walk(cls))
    assert 'attach_oracle' in {n.name for n in tree.body if isinstance(n,ast.FunctionDef)}
    checks+=2
    # Existing parent gate snapshots partials before original finalize; verify actual AST anchors.
    parent=gate.P/'packed_fp8_transport_research/fused/gpu_chain_gate.py'
    parent_tree=ast.parse(parent.read_text())
    chain_cls=next(n for n in parent_tree.body if isinstance(n,ast.ClassDef) and n.name=='Chain')
    run=next(n for n in chain_cls.body if isinstance(n,ast.FunctionDef) and n.name=='run')
    text=ast.unparse(run)
    assert 'snapshots[lane] = partials[lane].clone()' in text
    assert '.finalize_async(' in text
    assert 'self.prepare(kind, inputs[lane])' in text
    checks+=3
    assert not any(n.split('.')[0] in ('torch','vllm','flashinfer','cuda') for n in sys.modules)
    sys.meta_path.remove(blocker)
    result={'passed':True,'checks':checks,'CPU_only':True,'gpu_initialized':False,
        'shape_cases':len(gate.ROWS)*2,'routes':gate.ROUTES,'limits_unchanged':gate.PROJECT_LIMITS,
        'candidate_exact_class_fixture':True,'actual_parent_AG_MoE_finalize_reused':True,
        'source_pins':expected,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in here.glob('*.py')},
        'GPU_operator_qualified':False,'native_DBO_threads_qualified':False,'fullmodel_score':None}
    (here/'cpu-evidence.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k not in ('source_pins','source_sha256')}))


if __name__=='__main__':main()

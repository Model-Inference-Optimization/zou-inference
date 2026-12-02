"""CPU-only source pin, SM scope, compiled witness and launch contract checks."""
import ast,hashlib,importlib.util,json,sys,tempfile
from pathlib import Path


def main():
    here=Path(__file__).resolve().parent
    class Block:
        def find_spec(self,fullname,path=None,target=None):
            if fullname.split('.')[0] in ('torch','vllm','flashinfer'):raise AssertionError(fullname)
    blocker=Block();sys.meta_path.insert(0,blocker)
    spec=importlib.util.spec_from_file_location('_dense_sms_cpu',here/'gate.py');g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
    checks=0
    for p in here.glob('*.py'):ast.parse(p.read_text());compile(p.read_text(),str(p),'exec');checks+=1
    assert g.pins()==json.loads((here/'source-manifest.json').read_text())['sources'];checks+=1
    class DG:
        sm=188
        def get_num_sms(self):return self.sm
        def set_num_sms(self,sm):self.sm=sm
    dg=DG()
    for sm in g.SMS:
        with g.sm_scope(dg,sm):assert dg.sm==sm;checks+=1
        assert dg.sm==188;checks+=1
        try:
            with g.sm_scope(dg,sm):raise RuntimeError('fixture')
        except RuntimeError:pass
        assert dg.sm==188;checks+=1
    env={'CUDA_VISIBLE_DEVICES':'0,1,2,3','WORLD_SIZE':'4','LOCAL_WORLD_SIZE':'4'}
    args=g.parse(['--run-gpu','--output-dir',str(g.ROOT/'results/cpu-fixture')]);g.validate(args,env);checks+=1
    for key,value in [('CUDA_VISIBLE_DEVICES','4,5,6,7'),('WORLD_SIZE','8'),('LOCAL_WORLD_SIZE','1'),('TASK4_RUNTIME','1'),('PYTHONPATH',str(g.ROOT/'runtime'))]:
        bad=dict(env);bad[key]=value
        try:g.validate(args,bad)
        except ValueError:checks+=1
        else:raise AssertionError('bad environment accepted')
    assert len(g.SHAPES)==10 and all(m in (80,160) and n%128==k%128==0 for m,n,k in g.SHAPES);checks+=1
    # Parse a real pinned kernel template declaration to guard witness index15.
    header=g.SITE/'vllm/third_party/deep_gemm/include/deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh'
    source=header.read_text();params=source.split('template <',1)[1].split('CUTLASS_GLOBAL',1)[0]
    fields=[x.strip() for x in params.split(',')]
    assert 'kNumSMs' in fields[15];checks+=1
    # Temporary fixture remains inside this new patch directory and is removed by context.
    with tempfile.TemporaryDirectory(prefix='cpu-witness-',dir=here) as d:
        p=Path(d)/'kernel.cu'
        f=['0','4096','8192','128','128','1','128','128','128','128','128','128','2','128','256','94','GemmType::Normal','false','cutlass::bfloat16_t','epilogue::operators::Identity','false','false','false','true','false','128','4']
        p.write_text('auto ptr = &sm120_fp8_fp4_gemm_1d1d_impl<'+','.join(f)+'>);')
        assert g.kernel_witness(Path(d),4096,8192,94)[0]['compiled_sms']==94;checks+=1
        try:g.kernel_witness(Path(d),4096,8192,188)
        except RuntimeError:checks+=1
        else:raise AssertionError('wrong SM witness accepted')
    assert not any(n.split('.')[0] in ('torch','vllm','flashinfer') for n in sys.modules)
    sys.meta_path.remove(blocker)
    result={'passed':True,'checks':checks,'CPU_only':True,'gpu_initialized':False,'shapes':g.SHAPES,'sms':g.SMS,
        'sources':g.pins(),'script_sha256':hashlib.sha256((here/'gate.py').read_bytes()).hexdigest(),'GPU_qualified':False}
    (here/'cpu-evidence.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='sources'}))


if __name__=='__main__':main()

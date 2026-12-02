from __future__ import annotations
import ast
import copy
from hashlib import sha256
import importlib.util
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
from epdiag import integration
import build_config
HERE=Path(__file__).resolve().parent;NS=types.SimpleNamespace


class Modules:
    def __init__(self):self.saved={};self.all={}
    def add(self,name):
        self.saved[name]=sys.modules.get(name);m=types.ModuleType(name);sys.modules[name]=m;self.all[name]=m
        if '.'in name and name.rsplit('.',1)[0]in self.all:setattr(self.all[name.rsplit('.',1)[0]],name.rsplit('.',1)[1],m)
        return m
    def close(self):
        for name,old in reversed(list(self.saved.items())):
            if old is None:sys.modules.pop(name,None)
            else:sys.modules[name]=old


def extract_method(name,scope):
    tree=ast.parse((HERE/'epdiag/integration.py').read_text());install=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='install')
    cls=next(n for n in install.body if isinstance(n,ast.ClassDef)and n.name=='DeterministicEPExperts');node=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name==name));node.decorator_list=[]
    exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),node],type_ignores=[])),'<actualEPdiagmethod>','exec'),scope)
    return scope[name]


class Tensor:
    def __init__(self,numel,dtype='bf16'):self.n=numel;self.dtype=dtype;self.zeros=0;self.poison=99
    def numel(self):return self.n
    def zero_(self):self.zeros+=1;self.poison=0;return self


class Tests(unittest.TestCase):
    def test_original_native_sourcepins_match_snapshots(self):
        x=json.loads((HERE/'native-evidence.json').read_text())
        for p,row in x.items():self.assertEqual(sha256(row['text'].encode()).hexdigest(),row['sha256'])
    def test_apply_exact_source_original_closure_and_mapped_ids(self):
        calls=[]
        class Parent:
            def apply(self,*args):calls.append(('nativefallback',args))
        src=(HERE/'epdiag/adapter-source.txt').read_text();tree=ast.parse(src);cls=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Task3B12xEPExpertsV2'))
        fake=NS(int32='i32',int64='i64',float32='f32',uint8='u8')
        class Routes:
            ndim=2;shape=(1,6);dtype='i32'
            def is_contiguous(self):return True
        class Hidden:
            ndim=2;shape=(1,4096);dtype='bf16';device='cuda'
            def is_contiguous(self):return True
        class Raw:
            def __getitem__(self,item):return self
            def view(self,*a):return self
            def numel(self):return 10000
            def is_contiguous(self):return True
        scope=dict(_Base=Parent,torch=fake,os=os,_vllm_b12x=NS(_b12x_scratch_nbytes=lambda p:100),_align16=lambda n:(n+15)//16*16,remap_routes_into=lambda *a:calls.append(('remap',a)))
        exec(compile('from __future__ import annotations\n'+ast.unparse(cls),'<actualEPv2>','exec'),scope);Base=scope['Task3B12xEPExpertsV2'];original=Base.apply
        plan=NS(launch_plan=NS(deterministic_output=True,implementation='dynamic'))
        Base.apply=integration.clone_apply(original,lambda **kw:calls.append(('execute',kw)))
        self.assertEqual(Base.apply.__closure__,original.__closure__)
        obj=Base();obj.moe_config=NS(moe_parallel_config=NS(use_ep=True),experts_per_token=6,in_dtype='bf16');obj._task3_map_ptr=42;obj._task3_global_e=256
        obj._plan=lambda **k:plan;obj._prepared=lambda:NS(num_experts=64);weights=Routes();weights.dtype='f32';ids=Routes();mapping=NS(data_ptr=lambda:42,device='cuda');h=Hidden();raw=Raw()
        obj.apply(h,h,None,None,weights,ids,'silu',256,mapping,None,None,None,raw,None,False)
        self.assertEqual([r[0]for r in calls],['remap','execute']);self.assertIs(calls[-1][1]['plan'],plan)
        plan.launch_plan.deterministic_output=False
        with self.assertRaises(ValueError):obj.apply(h,h,None,None,weights,ids,'silu',256,mapping,None,None,None,raw,None,False)
        obj.moe_config.moe_parallel_config.use_ep=False;calls.clear();obj.apply(h,h,None,None,weights,ids,'silu',256,mapping,None,None,None,raw,None,False);self.assertEqual(calls[0][0],'nativefallback')
    def test_cleared_launch_each_call_then_native_and_original_unmodified(self):
        modules=Modules();torch=modules.add('torch');torch.bfloat16='bf16'
        calls=[]
        scope=dict(calls=calls)
        exec(compile("def native_launch(**kwargs):calls.append(('native',kwargs['workspace'].route_output.poison));return 'done'\ndef run(*,binding):return _launch_dynamic(**binding)\n",__file__,'exec'),scope)
        native_launch=scope['native_launch'];scope['_launch_dynamic']=native_launch;run=scope['run']
        impl=NS(b12x_moe_fp4=run,_launch_dynamic=native_launch,__file__=__file__)
        try:
            execute,cleared=integration.make_execute(impl);route=Tensor(6*4096);kwargs=dict(deterministic_output=True,dynamic_route_mode='grouped',workspace=NS(route_output=route),m=1,num_topk=6,k=4096)
            self.assertEqual(cleared(**kwargs),'done');route.poison=77;cleared(**kwargs)
            self.assertEqual(route.zeros,2);self.assertEqual(calls,[('native',0),('native',0)]);self.assertIs(impl._launch_dynamic,native_launch)
            with self.assertRaises(RuntimeError):cleared(**dict(kwargs,deterministic_output=False))
            self.assertEqual(route.zeros,2)
        finally:modules.close()
    def test_real_plan_method_completeMtopk_tails_and_capture_guard(self):
        modules=Modules();modules.add('b12x');moe=modules.add('b12x.moe');fused=modules.add('b12x.moe.fused_moe');seen=[];capturing=[False]
        class Caps:
            def __init__(self,**kw):self.__dict__.update(kw)
        def plan(c):
            seen.append(c);return NS(launch_plan=NS(implementation='dynamic',deterministic_output=c.deterministic_output),_core_workspace_plan=NS(tensor_specs=[NS(name='route_output',shape=(c.max_tokens*6,4096))]))
        fused.Caps=Caps;fused.plan=plan;native=NS(_is_current_stream_capturing=lambda:capturing[0]);fn=extract_method('_plan',dict(native=native,MoeDecodeConfig=lambda **kw:NS(**kw)))
        obj=NS(moe_config=NS(moe_parallel_config=NS(use_ep=True)),_quant_mode='w4a8_mx',_plans={},_prepared=lambda:NS(num_experts=64,hidden_size=4096,intermediate_size=2048,w1_fp4=NS(device='cuda'),plan='weights'),_swiglu_params=lambda a:(None,1.,0.))
        try:
            for n in(1,7,16,31,32,128,224,4097,8576,34304):
                p=fn(obj,tokens=n,topk=6,activation='silu');self.assertTrue(p.launch_plan.deterministic_output);self.assertEqual(seen[-1].decode_config.dynamic_tile_m,128);self.assertEqual(seen[-1].decode_config.dynamic_route_mode,'grouped');self.assertEqual(p._core_workspace_plan.tensor_specs[0].shape,(n*6,4096))
            count=len(seen);fn(obj,tokens=1,topk=6,activation='silu');self.assertEqual(len(seen),count)
            capturing[0]=True
            with self.assertRaises(RuntimeError):fn(obj,tokens=123,topk=6,activation='silu')
            with self.assertRaises(RuntimeError):fn(obj,tokens=1,topk=5,activation='silu')
        finally:modules.close()
    def test_zero_tokens_returns_without_execution(self):
        src=(HERE/'epdiag/adapter-source.txt').read_text();tree=ast.parse(src);cls=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Task3B12xEPExpertsV2'))
        class Base:pass
        scope=dict(_Base=Base,torch=NS(int32='i32',int64='i64',float32='f32'),os=os)
        exec(compile('from __future__ import annotations\n'+ast.unparse(cls),'<actualzero>','exec'),scope)
        original=scope['Task3B12xEPExpertsV2'].apply;calls=[];scope['Task3B12xEPExpertsV2'].apply=integration.clone_apply(original,lambda **kw:calls.append(kw))
        class T:
            def __init__(self,shape,dtype):self.shape=shape;self.ndim=2;self.dtype=dtype;self.device='cuda'
            def is_contiguous(self):return True
        obj=scope['Task3B12xEPExpertsV2']();obj.moe_config=NS(moe_parallel_config=NS(use_ep=True),experts_per_token=6,in_dtype='bf16');obj._task3_map_ptr=42;obj._task3_global_e=256
        h=T((0,4096),'bf16');ids=T((0,6),'i32');weights=T((0,6),'f32');obj.apply(h,h,None,None,weights,ids,'silu',256,NS(data_ptr=lambda:42,device='cuda'),None,None,None,T((1,),'bf16'),None,False)
        self.assertEqual(calls,[])
    def test_workspace_uses_actual_full_plan_plus_remap(self):
        src=(HERE/'epdiag/adapter-source.txt').read_text();tree=ast.parse(src);cls=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Task3B12xEPExpertsV2'))
        class Base:
            def workspace_shapes(self,*args):return (0,),(123,), (7,4096)
        scope=dict(_Base=Base,torch=NS(),os=os,_align16=lambda n:(n+15)//16*16)
        exec(compile('from __future__ import annotations\n'+ast.unparse(cls),'<actualworkspace>','exec'),scope)
        obj=scope['Task3B12xEPExpertsV2']();obj.moe_config=NS(moe_parallel_config=NS(use_ep=True),in_dtype=NS(itemsize=2))
        out=obj.workspace_shapes(7,0,4096,6,256,64,None,'silu')
        self.assertEqual(out,((0,),(304,), (7,4096)))
    def test_clean_config_no_legacy_sites_or_task3(self):
        c=build_config.make_config('agentx-2000-epdet-cpu');env=c['environment'];args=c['argv']
        self.assertFalse(any(k.startswith('TASK3_')for k in env));self.assertEqual(env['PYTHONPATH'],str(build_config.PACKAGE));self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0,1,2,3')
        self.assertNotIn('--enable-dbo',args);self.assertIn('--enable-expert-parallel',args);self.assertEqual(args[args.index('--tensor-parallel-size')+1],'1');self.assertFalse(c['provenance']['formal_eligible'])
    def test_targetprobe_original_bytes_and_parent_super_chain(self):
        self.assertEqual(sha256((HERE/'epdiag/target_probe.py').read_bytes()).hexdigest(),'15248d0c46dd0112613fc2afde17ace81b9fd926e40db95ea3f00992316de932')
        tree=ast.parse((HERE/'epdiag/worker.py').read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='DeterministicEPProbeWorker');calls=[]
        class Base:
            def init_worker_extension(self):calls.append('parent')
        ns=dict(NativeEPDiagnosticBase=Base,target_probe=NS(install=lambda self:calls.append('probe')or{}),os=os,json=json,integration=NS(status=lambda:{}))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[copy.deepcopy(cls)],type_ignores=[])),'<actualprobeclass>','exec'),ns)
        obj=ns['DeterministicEPProbeWorker']();obj._epdiag={};obj._epdiag_workspace={};obj.vllm_config=NS(parallel_config=NS(data_parallel_rank=0))
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):obj.init_worker_extension()
        self.assertEqual(calls,['parent','probe'])
    def test_exact_applyonly_two_changes(self):
        source=(HERE/'epdiag/integration.py').read_text();tree=ast.parse(source);fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='clone_apply')
        assignments={target.id:node.value.value for node in fn.body if isinstance(node,ast.Assign)and len(node.targets)==1 and isinstance((target:=node.targets[0]),ast.Name)and isinstance(node.value,ast.Constant)and isinstance(node.value.value,str)}
        original=(HERE/'epdiag/adapter-source.txt').read_text();cls=next(n for n in ast.parse(original).body if isinstance(n,ast.ClassDef)and n.name=='Task3B12xEPExpertsV2');apply=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='apply');text='\n'.join(original.splitlines()[apply.lineno-1:apply.end_lineno])+'\n'
        self.assertEqual(text.count(assignments['old']),1);self.assertEqual(text.count(assignments['final']),1)
        changed=text.replace(assignments['old'],assignments['new'],1).replace(assignments['final'],assignments['call'],1)
        self.assertEqual(changed.replace(assignments['new'],assignments['old'],1).replace(assignments['call'],assignments['final'],1),text)
    def test_launch_default_no_sourceGPU_orprocess(self):
        import launch
        self.assertNotIn('stop_owned',Path(launch.__file__).read_text());self.assertNotIn('kill(',Path(launch.__file__).read_text())
        with patch.object(launch.subprocess,'Popen',side_effect=AssertionError('process')),patch.object(launch.subprocess,'check_output',side_effect=AssertionError('GPU')):
            with tempfile.TemporaryDirectory()as temp:
                path=Path(temp)/'agentx-2000-epdet-cpu.json';path.write_text(json.dumps(build_config.make_config('agentx-2000-epdet-cpu')))
                with patch.object(launch,'W',Path(temp).parent):
                    # Mismatcheddirectory rejects before anypotentialaction.
                    with self.assertRaises(RuntimeError):launch.launch(path,False)
    def test_attention_workspace_exact_constant_before_anyallocation(self):
        from epdiag import attention_workspace as ws
        original=lambda device:'native'
        module=NS(_FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=128*2**20,_flashinfer_dsv4_workspace_by_device={},get_flashinfer_dsv4_workspace=original)
        config=NS(model_config=NS(max_model_len=327680),scheduler_config=NS(max_num_seqs=32,max_num_batched_tokens=8576))
        state=ws.apply(module,config);self.assertEqual(module._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE,512*2**20);self.assertIs(module.get_flashinfer_dsv4_workspace,original);self.assertEqual(state['extra_reservation_bytes'],384*2**20);self.assertFalse(state['attention_math_changed'])
        with self.assertRaises(RuntimeError):ws.apply(module,config)
        module._FLASHINFER_DSV4_WORKSPACE_BUFFER_SIZE=128*2**20;module._flashinfer_dsv4_workspace_by_device={'cuda':'allocated'}
        with self.assertRaises(RuntimeError):ws.apply(module,config)
    def test_nativeworkspaceview_capacity128fails512passes(self):
        source=json.loads((HERE/'workspace-source-evidence.json').read_text());text=next(v['text']for p,v in source.items()if p.endswith('/_prepared.py'))
        fn=copy.deepcopy(next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name=='_workspace_tensor_view'));ns=dict(math=__import__('math'),torch=NS(uint8='u8'),Tuple=tuple,Optional=object)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),fn],type_ignores=[])),'<actualnativeworkspaceview>','exec'),ns)
        class Buffer:
            def __init__(self,n):self.n=n
            def is_contiguous(self):return True
            def data_ptr(self):return 256
            def numel(self):return self.n
            def element_size(self):return 1
            def view(self,*a):return self
            def __getitem__(self,key):return self
        # Conservative fullhead/padded split scratch plusFP32LSE demonstrates
        # exactnativebytepartition, not an invented proof ofruntimeplan choice.
        shape=(192,64,16,512);dtype=NS(itemsize=2)
        view,end=ns['_workspace_tensor_view'](Buffer(128*2**20),byte_offset=0,shape=shape,dtype=dtype,alignment=16);self.assertIsNone(view)
        view,end=ns['_workspace_tensor_view'](Buffer(512*2**20),byte_offset=0,shape=shape,dtype=dtype,alignment=16);self.assertIsNotNone(view);self.assertEqual(end,192*64*16*512*2)
    def test_singleFC1overlay_onlyeligibility_change_and_pairmapping(self):
        source=(HERE/'fc1det/parent-phase1-register-source.txt').read_text();new=(HERE/'fc1det/phase1_register.py').read_text();old='and not trellis_direct_lut and not deterministic_output';replacement='and not trellis_direct_lut'
        self.assertEqual(source.count(old),1);self.assertEqual(source.replace(old,replacement,1),new);self.assertEqual(new.count('tok = tok // Int32(self.num_topk)'),2)
        tree=ast.parse(new);cls=next(n for n in tree.body if isinstance(n,ast.ClassDef));init=copy.deepcopy(next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='__init__'));init.decorator_list=[];ns=dict(SITU='situ')
        exec(compile(ast.fix_missing_locations(ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),init],type_ignores=[])),'<actualFC1constructor>','exec'),ns)
        for m in(16,64,128):
            obj=NS(tile_k=64,num_warps=4,threads_per_cta=128);ns['__init__'](obj,source_tile_m=m,deterministic_output=True,num_topk=6);self.assertTrue(obj.task3_register_epilogue);self.assertTrue(obj.deterministic_output);self.assertEqual(obj.num_topk,6)
    def test_standaloneFC1gate_sourcephysicalscope_anddet(self):
        import fc1_gate
        text=fc1_gate.source();ast.parse(text);self.assertIn('choices=range(0,4)',text);self.assertNotIn('choices=range(4,8)',text);self.assertIn("activation='silu',deterministic_output=True",text);self.assertIn('((tokenmap//6+17)%rows)*6+tokenmap%6',text)
    def test_original_numerical_threshold_and_noformal(self):
        src=(HERE/'compare.py').read_text();self.assertIn("m['relative_l2']<=.03",src);self.assertIn("m['cosine']>=.999",src)
        for f in HERE.rglob('*.py'):
            ast.parse(f.read_text())
            if f.name!='test_cpu.py':self.assertNotIn('/v1/jobs',f.read_text())
        for name in('torch','vllm','triton','cutlass'):self.assertNotIn(name,sys.modules)


if __name__=='__main__':unittest.main(verbosity=2)

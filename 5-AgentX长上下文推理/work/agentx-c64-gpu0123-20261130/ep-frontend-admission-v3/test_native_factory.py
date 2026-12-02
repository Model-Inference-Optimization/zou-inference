"""CPU execute SHA-pinned native factory AST with fake device/DSL leaves.

This exercises actual factory/activation-spec binding and native cache path;
it does not claim CUDA/CuTe compilation or numerical validity.
"""
from __future__ import annotations
import ast,dataclasses,hashlib,importlib.util,json,sys,types,unittest
from pathlib import Path
from unittest.mock import patch

HERE=Path(__file__).resolve().parent


class Key:
    def __init__(self,namespace,version,key):
        self.namespace=namespace;self.version=version
        self.json_key=json.dumps([namespace,version,key],default=str,sort_keys=True)
    @classmethod
    def from_key(cls,*args):return cls(*args)


class NativeSilu:
    def __init__(self,**kwargs):
        self.kwargs=kwargs;self.deterministic_output=kwargs['deterministic_output']
        self.external_materialized_fc1=kwargs['materialize_intermediate']
        self.external_materialized_fc2=self.external_materialized_fc1


class CandidateSilu(NativeSilu):pass


class Launch:
    def __init__(self,kernel,**kwargs):self._kernel=kernel


def fixture():
    names=['b12x','b12x.moe','b12x.moe.fused_moe','b12x.moe._shared',
           'b12x.moe._shared.kernels','b12x.moe._shared.kernels.dynamic',
           'b12x.moe._shared.kernels.silu','b12x.moe.fused_moe._impl',
           'b12x._lib','b12x._lib.compiler','cutlass','cutlass.base_dsl',
           'cutlass.base_dsl.compiler','candidate','torch']
    modules={name:types.ModuleType(name)for name in names}
    for name,module in modules.items():
        module.__path__=[]
        if '.'in name:
            parent,child=name.rsplit('.',1)
            if parent in modules:setattr(modules[parent],child,module)
    native=modules['b12x.moe.fused_moe._impl'];scope=vars(native)
    native.__file__=str(HERE/'native-impl.txt')
    modules['b12x.moe._shared.kernels.dynamic'].__file__=str(HERE/'native-dynamic.txt')
    silu=modules['b12x.moe._shared.kernels.silu'];silu.__file__=str(HERE/'native-silu.txt');silu.MoEDynamicKernelSilu=NativeSilu
    modules['candidate'].FrontendCap160Silu=CandidateSilu
    modules['b12x._lib.compiler'].KernelCompileSpec=Key
    modules['cutlass.base_dsl.compiler'].OptLevel=lambda n:('OptLevel',n)
    ct=types.SimpleNamespace(**{name:name for name in('Float8E4M3FN','Float8E8M0FNU','Float4E2M1FN','BFloat16','Float32','Int32','Int64','Uint8','Uint32')})
    cute=types.SimpleNamespace(AddressSpace=types.SimpleNamespace(gmem='gmem'),runtime=types.SimpleNamespace(make_fake_compact_tensor=lambda *a,**kw:('tensor',a,kw)))
    torch=modules['torch'];torch.int32='int32';torch.int64='int64';torch.bfloat16='bf16'
    scope.update(dataclass=dataclasses.dataclass,torch=torch,cutlass=ct,cute=cute,
        _normalize_quant_mode=lambda x:x,_W6A8_QUANT_MODES=set(),
        _normalize_swiglu_params=lambda *a:a[1:],_get_impl_mac=lambda *a:188,
        _is_w4a8_quant_mode=lambda x:x in('w4a8_mx','w4a8_nvfp4'),
        _dynamic_down_scale_enabled=lambda:False,_dynamic_work_source=lambda:'materialized_queue',
        _select_dynamic_tile_mn=lambda *a,**kw:(kw['planned_tile_m'],128),
        _w4a8_dynamic_materialized_enabled=lambda **kw:True,
        _DYNAMIC_SWAP_AB_OVERRIDE=None,align_up=lambda n,a:((n+a-1)//a)*a,
        _first_env=lambda *a:None,planning=lambda:False,_DYNAMIC_KERNEL_CACHE={},
        _DynamicMoEW4A8Launch=Launch,make_ptr=lambda *a,**kw:('ptr',a,kw),
        raise_if_kernel_resolution_frozen=lambda *a,**kw:None,
        current_cuda_stream=lambda:'stream',KernelCompileSpec=Key)
    calls=[]
    def compiler(launch,*args,**kwargs):
        result=types.SimpleNamespace(launch=launch,compile_spec=kwargs['compile_spec'])
        calls.append(result);return result
    native.b12x_compile=compiler;native._launch_dynamic=lambda **kw:'launched'
    tree=ast.parse((HERE/'native-impl.txt').read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))and n.name in('_ActivationKernelSpec','_get_dynamic_kernel')]
    code=ast.Module(body=[ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0),*nodes],type_ignores=[])
    with patch.dict(sys.modules,modules):
        exec(compile(ast.fix_missing_locations(code),'pinned-native-ast','exec'),scope)
    spec=native._ActivationKernelSpec('silu',True,object,NativeSilu)
    native._get_activation_kernel_spec=lambda activation,**kwargs:spec
    return modules,native,calls


class NativeFactoryCPU(unittest.TestCase):
    def setUp(self):
        self.modules,self.native,self.compiles=fixture();self.ctx=patch.dict(sys.modules,self.modules);self.ctx.start()
        spec=importlib.util.spec_from_file_location('admission_factory_under_test',HERE/'factory.py')
        self.factory=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.factory)
        self.factory.install()
        self.kw=dict(E=64,m=1000,k=4096,n=2048,num_topk=6,max_rows=6016,
            topk_ids_dtype='int32',fast_math=False,mac_override=188,
            activation='silu',quant_mode='w4a8_mx',w4a8_repacked=True,
            share_input_across_experts=True,deterministic_output=True,
            planned_tile_m=128,planned_num_tokens=1000)
    def tearDown(self):self.ctx.stop()
    def test_actual_native_function_executes_original_and_candidate_class(self):
        a,mac=self.native._get_dynamic_kernel(**self.kw)
        with self.factory.use('cap160'):b,capmac=self.native._get_dynamic_kernel(**self.kw)
        self.assertIs(type(a.launch._kernel),NativeSilu)
        self.assertIs(type(b.launch._kernel),CandidateSilu)
        self.assertEqual((mac,capmac),(188,188))
        self.assertEqual(a.compile_spec.namespace,'integration.tp_moe.dynamic')
        self.assertEqual(b.compile_spec.namespace,'task4.frontend_admission.cap160')
        self.assertEqual(json.loads(b.compile_spec.json_key)[2][0],a.compile_spec.json_key)
        self.assertEqual(b.launch._kernel.kwargs['mma_tiler_mn'],(128,128))
    def test_actual_cache_domains_are_private_and_reused(self):
        a,_=self.native._get_dynamic_kernel(**self.kw)
        with self.factory.use('cap160'):
            b,_=self.native._get_dynamic_kernel(**self.kw)
            b2,_=self.native._get_dynamic_kernel(**self.kw)
        a2,_=self.native._get_dynamic_kernel(**self.kw)
        self.assertIs(a,a2);self.assertIs(b,b2);self.assertIsNot(a,b)
        self.assertEqual(len(self.compiles),2)
        self.assertEqual(len(self.native._DYNAMIC_KERNEL_CACHE),1)
    def test_runtime_mac_does_not_leak_via_shape_only_native_cache(self):
        self.native._get_dynamic_kernel(**self.kw)
        with self.assertRaisesRegex(RuntimeError,'must be188'):
            self.native._get_dynamic_kernel(**dict(self.kw,mac_override=160))
    def test_invalid_rows_or_materialized_recipe_rejected_before_compile(self):
        for change in(dict(m=1),dict(max_rows=6000),dict(direct_routing=True),dict(share_input_across_experts=False),dict(planned_num_tokens=1001)):
            with self.assertRaises(RuntimeError):self.native._get_dynamic_kernel(**dict(self.kw,**change))
        self.assertFalse(self.compiles)
    def test_none_mac_verified_against_actual_native_return(self):
        self.native._get_impl_mac=lambda *a:160
        with self.assertRaisesRegex(RuntimeError,'remain188'):
            self.native._get_dynamic_kernel(**dict(self.kw,mac_override=None))

    def test_actual_silu_ctor_and_generated_subclass_inherit_kernel(self):
        class Backend:
            def __init__(self,*args,**kwargs):self.args=args;self.kwargs=kwargs
            def kernel(self):pass
        silu_tree=ast.parse((HERE/'native-silu.txt').read_text())
        cls=next(n for n in silu_tree.body if isinstance(n,ast.ClassDef)and n.name=='MoEDynamicKernelSilu')
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        env=dict(MoEDynamicKernelBackend=Backend)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,cls],type_ignores=[])),'native-silu-ctor','exec'),env)
        actual_silu=env['MoEDynamicKernelSilu']
        candidate_tree=ast.parse((HERE/'candidate.py').read_text())
        cap=next(n for n in candidate_tree.body if isinstance(n,ast.ClassDef))
        env.update(_OriginalSilu=actual_silu,cute=types.SimpleNamespace(jit=lambda f:f))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,cap],type_ignores=[])),'actual-candidate-wrapper','exec'),env)
        candidate=env['FrontendCap160Silu']
        obj=candidate(sf_vec_size=16,mma_tiler_mn=(128,128),quant_recipe='w4a8_mx',w4a8_repacked=True,deterministic_output=True,num_topk=6,materialize_intermediate=True)
        self.assertIs(candidate.__init__,actual_silu.__init__)
        self.assertIs(candidate.kernel,Backend.kernel)
        self.assertEqual(obj.args,(16,(128,128)))
        self.assertEqual(obj.kwargs['activation'],'silu')
        self.assertTrue(obj.kwargs['deterministic_output'])
        self.assertNotIn('kernel',candidate.__dict__)

    def test_inherited_launch_route_clear_and_short_workspace(self):
        class Route:
            dtype='bf16'
            def __init__(self,n):self.n=n;self.clears=0
            def numel(self):return self.n
            def zero_(self):self.clears+=1
        route=Route(1000*6*4096)
        result=self.native._launch_dynamic(deterministic_output=True,dynamic_route_mode='grouped',workspace=types.SimpleNamespace(route_output=route),m=1000,num_topk=6,k=4096)
        self.assertEqual((route.clears,result),(1,'launched'))
        route.n-=1
        with self.assertRaisesRegex(RuntimeError,'Full route output'):
            self.native._launch_dynamic(deterministic_output=True,dynamic_route_mode='grouped',workspace=types.SimpleNamespace(route_output=route),m=1000,num_topk=6,k=4096)


if __name__=='__main__':unittest.main()

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace as NS
import ast,importlib.util,sys,unittest
from moestream import runtime


class FakeTensor:
    is_cuda=True
    def __init__(self,name):self.name=name;self.records=[]
    def record_stream(self,stream):self.records.append(stream.name)
class FakeStream:
    def __init__(self,name,log):self.name=name;self.log=log
    def wait_event(self,event):self.log.append(('wait',self.name,event.name))
class FakeEvent:
    def __init__(self,name,log):self.name=name;self.log=log
    def record(self,stream):self.log.append(('record',self.name,stream.name))
class FakeFront:
    def __init__(self,log):self.log=log
    @contextmanager
    def capped(self):
        self.log.append(('cap',True))
        try:yield
        finally:self.log.append(('cap',False))


class RuntimeCPU(unittest.TestCase):
    def setup_runtime(self):
        self.log=[];self.main=FakeStream('main',self.log);self.current=self.main
        self.ctx=NS(id=0,compute_stream=self.main,current_stream=self.main,forward_context=NS(cudagraph_runtime_mode=NS(name='NONE'),dp_metadata=NS(get_chunk_sizes_across_dp_rank=lambda:[128,4097,6,6])))
        def update(stream):self.current=stream;self.ctx.current_stream=stream
        self.ctx.update_stream=update
        ub=NS(_THREAD_ID_TO_CONTEXT={get_ident():0},_CURRENT_CONTEXTS=[self.ctx,None])
        torch=NS(Tensor=FakeTensor,cuda=NS(is_current_stream_capturing=lambda:False))
        self.state=dict(streams=[FakeStream('moe0',self.log),FakeStream('moe1',self.log)],ready=[FakeEvent('ready0',self.log),FakeEvent('ready1',self.log)],done=[FakeEvent('done0',self.log),FakeEvent('done1',self.log)],expert_done=[FakeEvent('expert0',self.log),FakeEvent('expert1',self.log)],last_expert=None,calls=[0,0],expert_calls=[0,0],fallback_calls=0,failures=[])
        self.selfobj=NS(prepare_finalize=NS(supports_async=lambda:True,supports_dbo=lambda:True),fused_experts=NS(_epdiag=True,_lora_context=None))
        def old_experts(owner,*args,**kwargs):self.log.append(('experts',self.current.name));return FakeTensor('fused')
        def old_apply(owner,hidden_states,shared_experts=None):
            self.log.append(('prepare',self.current.name));out=self.experts(owner,hidden_states=hidden_states)
            self.log.append(('finalize-own-receiver',self.current.name))
            if shared_experts is not None:shared_experts._output[self.ctx.id]=FakeTensor('shared')
            return out
        self.apply,self.experts=runtime.make_wrappers(old_apply,old_experts,torch,ub,lambda:self.current,FakeFront(self.log),self.state,lambda:NS(_num_ubatches=2))
        return torch,ub
    def test_moe_entry_expert_done_before_finalize_restore_and_lifetimes(self):
        self.setup_runtime();x=FakeTensor('input');shared=NS(enable_dbo=True,_output=[None,None]);out=self.apply(self.selfobj,x,shared_experts=shared)
        self.assertEqual(x.records,['moe0','moe0']);self.assertEqual(out.records,['moe0','main']);self.assertEqual(shared._output[0].records,['main'])
        self.assertLess(self.log.index(('record','expert0','moe0')),self.log.index(('finalize-own-receiver','moe0')))
        self.assertEqual((self.current,self.ctx.current_stream,self.ctx.compute_stream),(self.main,self.main,self.main));self.assertIsNone(runtime._SCOPE.get())
        self.assertEqual(self.log[-2:],[('record','done0','moe0'),('wait','main','done0')])
    def test_previous_expert_chain_no_previous_reduce_wait(self):
        self.setup_runtime();self.state['last_expert']=1;self.apply(self.selfobj,FakeTensor('input'))
        self.assertIn(('wait','moe0','expert1'),self.log)
        self.assertLess(self.log.index(('wait','moe0','expert1')),self.log.index(('experts','moe0')))
        self.assertFalse(any('reduce'in str(event)for event in self.log))
    def test_small_fallback_retains_main_but_joins_global_expert_chain(self):
        self.setup_runtime();self.ctx.forward_context.dp_metadata.get_chunk_sizes_across_dp_rank=lambda:[6,6,6,6];self.state['last_expert']=1
        self.apply(self.selfobj,FakeTensor('input'))
        self.assertIn(('experts','main'),self.log);self.assertIn(('wait','main','expert1'),self.log)
        self.assertNotIn(('cap',True),self.log);self.assertEqual(self.state['calls'],[0,0]);self.assertEqual(self.state['expert_calls'],[1,0])
    def test_capture_fallback_has_no_events_or_ctx_mutation(self):
        torch,_=self.setup_runtime();torch.cuda.is_current_stream_capturing=lambda:True;self.apply(self.selfobj,FakeTensor('input'))
        self.assertEqual(self.log,[('prepare','main'),('experts','main'),('finalize-own-receiver','main')]);self.assertIs(self.ctx.compute_stream,self.main)
    def test_exception_restores_stream_and_scope(self):
        self.setup_runtime()
        def fail(*a,**k):raise RuntimeError('injected-native-error')
        self.apply,_=runtime.make_wrappers(fail,fail,NS(Tensor=FakeTensor,cuda=NS(is_current_stream_capturing=lambda:False)),NS(_THREAD_ID_TO_CONTEXT={get_ident():0},_CURRENT_CONTEXTS=[self.ctx,None]),lambda:self.current,FakeFront(self.log),self.state,lambda:NS(_num_ubatches=2))
        with self.assertRaisesRegex(RuntimeError,'injected'):self.apply(self.selfobj,FakeTensor('input'))
        self.assertIs(self.ctx.compute_stream,self.main);self.assertIs(self.current,self.main);self.assertIsNone(runtime._SCOPE.get());self.assertEqual(len(self.state['failures']),1)
    def test_exact_native_apply_executes_with_original_prepare_and_finalize(self):
        self.setup_runtime();events=self.log
        source=(Path(__file__).parent/'native-source/modular_kernel.py').read_text();tree=ast.parse(source)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='FusedMoEKernelModularImpl')
        call=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='apply')
        future=ast.ImportFrom(module='__future__',names=[ast.alias(name='annotations')],level=0)
        env=dict(MoEActivation=NS(SILU='silu'),UnfinalizedMoEOutput=type('Unfinalized',(),{}))
        exec(compile(ast.fix_missing_locations(ast.Module(body=[future,call],type_ignores=[])),'native-modular-apply-ast','exec'),env)
        class Input(FakeTensor):
            shape=(100,4096);dtype='bf16'
            def size(self,n):return self.shape[n]
            def new_empty(self,shape):return FakeTensor('native-output')
        class Weight(FakeTensor):shape=(64,4096,2048)
        x=Input('native-input');w=Weight('weight')
        owner=self.selfobj;owner.fused_experts.output_hidden_dim=lambda n:n
        owner._prepare=lambda *a:(events.append(('original-prepare',self.current.name))or(x,None,None,FakeTensor('ids'),FakeTensor('weights')))
        owner._finalize=lambda *a,**k:(events.append(('original-finalize-own-receiver',self.current.name))or a[0])
        owner._fused_experts=lambda **k:self.experts(owner,**k)
        native_apply=env['apply']
        self.apply,_=runtime.make_wrappers(native_apply,lambda *a,**k:FakeTensor('unused'),NS(Tensor=FakeTensor,cuda=NS(is_current_stream_capturing=lambda:False)),NS(_THREAD_ID_TO_CONTEXT={get_ident():0},_CURRENT_CONTEXTS=[self.ctx,None]),lambda:self.current,FakeFront(events),self.state,lambda:NS(_num_ubatches=2))
        self.apply(owner,x,w,w,FakeTensor('ids'),FakeTensor('weights'))
        self.assertIn(('original-prepare','moe0'),events);self.assertIn(('original-finalize-own-receiver','moe0'),events)
        self.assertLess(events.index(('record','expert0','moe0')),events.index(('original-finalize-own-receiver','moe0')))
        self.assertIs(self.ctx.compute_stream,self.main)

    def test_sources_parse_and_no_gpu_imports(self):
        root=Path(__file__).parent
        for p in root.rglob('*.py'):ast.parse(p.read_text())
        for name in('torch','vllm','cuda','cutlass','triton'):self.assertNotIn(name,sys.modules)
    def test_native_boundary_still_calls_original_prepare_and_finalize(self):
        source=(Path(__file__).parent/'native-source/modular_kernel.py').read_text();tree=ast.parse(source)
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='FusedMoEKernelModularImpl');call=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='apply')
        names=[n.func.attr for n in ast.walk(call)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)]
        self.assertIn('_prepare',names);self.assertIn('_fused_experts',names);self.assertIn('_finalize',names)


if __name__=='__main__':unittest.main()

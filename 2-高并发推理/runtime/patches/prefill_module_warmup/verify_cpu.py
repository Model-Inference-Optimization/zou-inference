import unittest
from types import SimpleNamespace as NS
import preload

class Kernel:
    def __init__(self, loaded=False): self.module = object() if loaded else None; self.calls = 0
    def _init_handles(self): self.calls += 1; self.module = object()
class Jit:
    def __init__(self,caches): self.device_caches = caches
class Tests(unittest.TestCase):
    def test_device_scope_alias_and_residency(self):
        a,b,c=Kernel(),Kernel(True),Kernel()
        jit=Jit({0:({"a":a,"b":b,"alias":a},),1:({"c":c},)})
        found=preload.cache_kernels([jit,object()],Jit,Kernel,0)
        self.assertEqual(found,[a,b]);self.assertEqual(preload.load_handles(found),1)
        self.assertEqual((a.calls,b.calls,c.calls),(1,0,0))
        self.assertEqual(preload.load_handles(found),0)
    def test_unresolved_compile_rejected(self):
        with self.assertRaisesRegex(RuntimeError,"unresolved"):
            preload.cache_kernels([Jit({0:({"pending":object()},)})],Jit,Kernel,0)
    def test_actual_stride_specializations(self):
        keys=[NS(topk=512,block_size=64,block_table_stride=516)]
        self.assertEqual(preload.topk_cases(keys,[516,2064]),[(512,64,516),(512,64,2064)])
    def test_local_preload_precedes_collective_forward(self):
        events=[]
        worker=NS(device=7,get_model=lambda:"model",scheduler_config=NS(max_num_batched_tokens=8192),
                  vllm_config=NS(compilation_config=NS(cudagraph_capture_sizes=[4,16,128])))
        def original(w,**kw):
            self.assertIs(w,worker);self.assertEqual(kw,{"process_local_only":True});events.append("local")
        def resident(w): self.assertIs(w,worker);events.append("handles")
        def gemm(model,n): self.assertEqual((model,n),("model",8192));events.append("gemm")
        def moe(w,sizes): self.assertEqual(sizes,[4,16,128]);events.append("moe")
        def sync(device): self.assertEqual(device,7);events.append("sync")
        preload.startup_prelude(worker,original,resident,gemm,moe,sync)
        self.assertEqual(events,["local","handles","gemm","moe","sync","handles"])

    def test_inert_import(self):
        import sys
        self.assertNotIn("torch",sys.modules);self.assertNotIn("vllm",sys.modules)
if __name__=="__main__": unittest.main(verbosity=2)

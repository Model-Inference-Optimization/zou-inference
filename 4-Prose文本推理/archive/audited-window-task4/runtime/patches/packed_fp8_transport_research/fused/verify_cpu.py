"""Execute both producer kernel bodies on CPU; quantify what is and isn't proven."""
from __future__ import annotations
import ast,__future__,hashlib,json,sys
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from packed_fp8_transport_research.fused.packet_layout import PacketLayout,validate_views
BASE=HERE.parents[1]/"agrs_fp8_research"

def extract_kernel(path,cls):
    tree=ast.parse(path.read_text())
    node=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==cls)
    fn=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=="kernel")
    fn.decorator_list=[]
    return ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]))

def cpu_native_intrinsics(np,torch):
    # Faithful CPU surrogate for the source inline-asm semantics. This is NOT
    # GPU byte parity: actual GPU gate separately compares the native intrinsic.
    def pow2(value):
        bits=np.asarray(np.float32(value)).view(np.uint32).item()
        if bits&0x7fffff:bits=(bits+0x800000)&0x7f800000
        return np.asarray(np.uint32(bits)).view(np.float32).item(),np.uint32((bits>>23)&255)
    def inv(value):return np.float32(0 if value==0 else 2.0**(127-int(value)))
    def cvt(*values):
        # Native uses cvt.rn.satfinite; clamp then CPU E4M3 conversion.
        packed=torch.tensor(values,dtype=torch.float32).clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8).tolist()
        return np.uint32(sum(int(x)<<(8*i) for i,x in enumerate(packed)))
    intrinsics=HERE.parents[2]/"venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x/_lib/intrinsics.py"
    # parents[2] is patches; the runtime venv is two levels higher.
    intrinsics=Path("/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/b12x/_lib/intrinsics.py")
    tree=ast.parse(intrinsics.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="quantize_block_fp8_mx")
    fn.decorator_list=[]
    ns={"Float32":np.float32,"Uint32":np.uint32,"FLOAT8_E4M3_MAX":448.,
        "pow2_ceil_ue8m0":pow2,"ue8m0_to_output_scale":inv,"cvt_f32x4_to_e4m3x4":cvt,
        "cutlass":NS(range_constexpr=range),"cute":NS(make_rmem_tensor=lambda shape,dtype:np.zeros(shape,dtype=dtype))}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),"<native_quant_body_CPU_surrogate>","exec",
                 flags=__future__.annotations.compiler_flag),ns)
    return ns["quantize_block_fp8_mx"]

class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch,numpy as np
        cls.t,cls.np=torch,np
        assert not torch.cuda.is_initialized()
    def test_actual_producer_bodies_same_native_quant_algorithm(self):
        t,np=self.t,self.np
        thread={"id":0}
        cute=NS(make_rmem_tensor=lambda shape,dtype:np.zeros(shape,dtype=dtype),
                arch=NS(thread_idx=lambda:(thread["id"]%128,0,0),block_idx=lambda:(thread["id"]//128,0,0)))
        ns={"cutlass":NS(Float32=np.float32,Uint32=np.uint32,Uint8=np.uint8,Int32=int,range_constexpr=range),
            "cute":cute,"fmax_f32":np.fmax,"fabs_f32":np.abs,
            "quantize_block_fp8_mx":cpu_native_intrinsics(np,t)}
        exec(compile(extract_kernel(BASE/"source_quant.py","SourceQuant"),"<original_source_quant_cpu_body>","exec",
                     flags=__future__.annotations.compiler_flag),ns)
        original=ns["kernel"]
        exec(compile(extract_kernel(HERE/"source_quant_packet.py","SourceQuantPacket"),"<packet_source_quant_cpu_body>","exec",
                     flags=__future__.annotations.compiler_flag),ns)
        candidate=ns["kernel"]
        for rows,hidden,topk,id_bytes in ((1,32,3,4),(3,96,6,8),(2,4096,6,4)):
            layout=PacketLayout.make(hidden,topk,id_bytes)
            # Real BF16 round-to-nearest inputs, range extremes and signed zero.
            a=t.linspace(-17.,17.,rows*hidden).bfloat16()
            a[:min(32,a.numel())]=0
            if a.numel()>64:
                a[32:64]=t.finfo(t.bfloat16).max
                a[64:min(96,a.numel())]=t.finfo(t.bfloat16).tiny
            values=a.float().numpy()
            weights=np.arange(rows*topk*4,dtype=np.uint8)
            ids=np.arange(rows*topk*id_bytes,dtype=np.uint8)^np.uint8(173)
            q=np.empty(rows*hidden,dtype=np.uint8);scale=np.empty(rows*hidden//32,dtype=np.uint8)
            packet=np.full(rows*layout.row_bytes,165,dtype=np.uint8)
            owner=NS(**layout.__dict__,groups=hidden//32)
            for index in range(rows*hidden//32):
                thread["id"]=index
                original(None,values,q,scale,rows*hidden//32)
                candidate(owner,values,weights,ids,packet,rows*hidden//32)
            views=layout.views(t.from_numpy(packet.reshape(rows,layout.row_bytes)))
            validate_views(*views,require_cuda=False)
            self.assertTrue(np.array_equal(views[0].numpy(),q.reshape(rows,hidden)))
            self.assertTrue(np.array_equal(views[1].numpy(),scale.reshape(rows,hidden//32)))
            self.assertTrue(np.array_equal(views[2].view(t.uint8).numpy(),weights.reshape(rows,topk*4)))
            self.assertTrue(np.array_equal(views[3].view(t.uint8).numpy(),ids.reshape(rows,topk*id_bytes)))
            coverage=np.zeros(layout.row_bytes,dtype=bool)
            for off,width in ((0,hidden),(layout.scale_offset,hidden//32),(layout.weight_offset,topk*4),(layout.id_offset,topk*id_bytes)):
                coverage[off:off+width]=True
            self.assertTrue(np.all(packet.reshape(rows,-1)[:,~coverage]==0))
    def test_zero_row_packet_contract(self):
        t=self.t
        layout=PacketLayout.make(4096,6,4)
        packet=t.empty((0,layout.row_bytes),dtype=t.uint8)
        q,s,w,i=layout.views(packet)
        validate_views(q,s,w,i,require_cuda=False)
        self.assertEqual(q.shape[0],0)
        self.assertEqual(s.shape[0],0)
        self.assertEqual(w.shape[0],0)
        self.assertEqual(i.shape[0],0)

    def test_zero_copy_fields_and_strided_route_addressing(self):
        t=self.t
        for rows in (0,1,7):
            for ids in (4,8):
                layout=PacketLayout.make(4096,6,ids)
                packet=t.arange(rows*layout.row_bytes,dtype=t.int64).to(t.uint8).reshape(rows,-1 if rows else layout.row_bytes)
                q,s,w,i=layout.views(packet)
                validate_views(q,s,w,i,require_cuda=False)
                for field in (q,s,w,i):
                    self.assertEqual(field.untyped_storage().data_ptr(),packet.untyped_storage().data_ptr())
                # This is the exact replacement for kernel's flat route slot.
                for slot in range(rows*6):
                    row,col=divmod(slot,6)
                    self.assertEqual(i.data_ptr()+((row*i.stride(0))+col)*ids,
                                     packet.data_ptr()+row*layout.row_bytes+layout.id_offset+col*ids)
    def test_generated_source_routes_no_flatten_and_four_stride_layouts(self):
        manifest=json.loads((HERE/"generation.json").read_text())
        for name,expected in manifest["source_sha256"].items():
            self.assertEqual(hashlib.sha256((BASE/name).read_bytes()).hexdigest(),expected)
        for name,expected in manifest["output_sha256"].items():
            self.assertEqual(hashlib.sha256((HERE/name).read_bytes()).hexdigest(),expected)
        impl=(HERE/"packet_impl.py").read_text()
        dyn=(HERE/"packet_dynamic.py").read_text()
        self.assertNotIn("_flatten_routing_ids(topk_ids)",impl)
        self.assertNotIn("_flatten_routing_weights(topk_weights)",impl)
        self.assertEqual(impl.count("stride=(self._task3_packet_row_bytes, 1)"),4)
        self.assertEqual(impl.count("stride=(self._task3_ids_row_stride, 1)"),2)
        self.assertEqual(impl.count("stride=(self._task3_packet_row_bytes // 4, 1)"),2)
        self.assertIn("packet-strided-v1",impl)
        self.assertIn("topk_ids[slot // Int32(topk_ids.shape[1]), slot % Int32(topk_ids.shape[1])]",dyn)
        self.assertIn("Int32(topk_ids.shape[0]) * Int32(topk_ids.shape[1])",dyn)
        # FC1 payload byte construction and FC2 intrinsic remain unaltered.
        def node_text(text,name):
            node=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef) and n.name==name)
            return ast.dump(node,include_attributes=False)
        self.assertEqual(node_text(dyn,"_task3_load_prequant_k32"),
                         node_text((BASE/"task3_fp8_dynamic.py").read_text(),"_task3_load_prequant_k32"))
        for f in HERE.glob("*.py"):ast.parse(f.read_text())

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contract))
    import torch
    record={"passed":result.wasSuccessful(),"tests":result.testsRun,"cuda_initialized":torch.cuda.is_initialized(),
            "producer_kernel_bodies_executed_on_CPU":True,
            "native_quant_function_body_executed_with_CPU_inline_asm_surrogates":True,
            "GPU_quant_bitwise_parity":"pending_real_native_vs_fused_GPU_gate",
            "CUTE_consumer_compiled":False,"full_model_qualified":False}
    path=HERE/("cpu-evidence-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")+".json")
    path.write_text(json.dumps(record,indent=2)+"\n")
    print(json.dumps({"evidence":str(path),**record}))
    raise SystemExit(0 if result.wasSuccessful() and not torch.cuda.is_initialized() else 1)

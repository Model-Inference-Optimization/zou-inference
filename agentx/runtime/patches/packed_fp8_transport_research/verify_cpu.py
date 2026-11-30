"""CPU byte contract + actual Triton interpreter kernels; no CUDA initialization."""
from __future__ import annotations
import ast,copy,hashlib,json,os,random,sys
from datetime import datetime,timezone
from pathlib import Path
from types import SimpleNamespace
import unittest

os.environ["CUDA_VISIBLE_DEVICES"]=""
os.environ["TRITON_INTERPRET"]="1"
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from packed_fp8_transport_research import packed_transport as p

class FakeTensor:
    def __init__(self, rows, width, dtype, byte_rows, device=None,contiguous=True):
        self.shape=(rows,width);self.ndim=2;self.dtype=dtype
        self.data=byte_rows;self.device=device or DEVICE;self.contiguous=contiguous
    def is_contiguous(self):return self.contiguous
    def element_size(self):return {"u8":1,"f32":4,"i32":4,"i64":8}[self.dtype]

DEVICE=SimpleNamespace(type="cuda")
CAPTURE=False
T=SimpleNamespace(uint8="u8",float32="f32",int32="i32",int64="i64",
                  cuda=SimpleNamespace(is_current_stream_capturing=lambda:CAPTURE))

def bytes_rows(rows,width,seed):
    rng=random.Random(seed)
    return [bytes(rng.randrange(256) for _ in range(width)) for _ in range(rows)]

def fields(rows,hidden=4096,topk=8,id_bytes=4,seed=1):
    specs=((hidden,"u8",1),(hidden//32,"u8",1),(topk,"f32",4),(topk,"i32" if id_bytes==4 else "i64",id_bytes))
    return tuple(FakeTensor(rows,w,dtype,bytes_rows(rows,w*size,seed+i)) for i,(w,dtype,size) in enumerate(specs))

class ReferenceCodec:
    def pack(self,fs,layout):
        return FakeTensor(fs[0].shape[0],layout.row_bytes,"u8",p.pack_reference([x.data for x in fs],layout))
    def unpack(self,packet,layout,templates):
        return tuple(FakeTensor(packet.shape[0],t.shape[1],t.dtype,rows)
                     for rows,t in zip(p.unpack_reference(packet.data,layout),templates))

class Contract(unittest.TestCase):
    def test_reference_all_shapes_are_bit_exact(self):
        for hidden in (32,96,4096,7168):
            for topk in (3,6,8):
                for ids in (4,8):
                    fs=fields(5,hidden,topk,ids)
                    layout=p.Layout.make(hidden,topk,ids)
                    packed=p.pack_reference([x.data for x in fs],layout)
                    restored=p.unpack_reference(packed,layout)
                    self.assertEqual(restored,[x.data for x in fs])
                    used=set()
                    for offset,width in zip(layout.offsets,layout.widths):
                        used.update(range(offset,offset+width))
                    for packet in packed:
                        self.assertTrue(all(packet[i]==0 for i in range(layout.row_bytes) if i not in used))

    def test_actual_dispatch_unequal_rank_order_and_one_call(self):
        for sizes in ((32,32,32,32),(0,1,3,7),(7,0,1,3),(1,1,1,2)):
            peers=[fields(n,96,3,8,seed=37+i) for i,n in enumerate(sizes)]
            layout=p.Layout.make(96,3,8)
            all_packets=sum([p.pack_reference([x.data for x in fs],layout) for fs in peers],[])
            for rank,fs in enumerate(peers):
                calls=[]
                def gather(packet,dim,sizes):
                    self.assertFalse(isinstance(packet,list))
                    self.assertEqual(packet.data,p.pack_reference([x.data for x in fs],layout))
                    calls.append((dim,sizes))
                    return FakeTensor(sum(sizes),layout.row_bytes,"u8",all_packets)
                group=SimpleNamespace(world_size=4,rank_in_group=rank,all_gatherv=gather)
                owner=SimpleNamespace(_get_comm_group=lambda sp:group,_get_sizes=lambda rows,g:list(sizes))
                def fallback(*a,**kw):raise AssertionError("unexpected fallback")
                dispatch=p.make_dispatch(fallback,T,ReferenceCodec())
                result=dispatch(owner,fs[0],fs[2],fs[3],extra_tensors=[fs[1]])
                q,w,i,extra=result
                actual=(q,extra[0],w,i)
                for idx,out in enumerate(actual):
                    self.assertEqual(out.data,sum([peer[idx].data for peer in peers],[]))
                self.assertEqual(len(calls),1)

    def test_fallbacks_do_not_mutate_inputs(self):
        global CAPTURE
        fs=fields(2);calls=[]
        dispatch=p.make_dispatch(lambda *a,**kw:calls.append(kw) or "native",T,ReferenceCodec())
        for change in ("capture","bf16","no_scale","strided","shape"):
            q,s,w,i=copy.deepcopy(fs)
            extras=[s]
            if change=="capture":CAPTURE=True
            if change=="bf16":q.dtype="bf16"
            if change=="no_scale":extras=None
            if change=="strided":i.contiguous=False
            if change=="shape":s.shape=(2,7)
            self.assertEqual(dispatch(None,q,w,i,extra_tensors=extras),"native")
            CAPTURE=False
        self.assertEqual(len(calls),5)

    def test_real_triton_interpreter_kernels(self):
        import torch
        from packed_fp8_transport_research.triton_codec import TritonCodec
        self.assertFalse(torch.cuda.is_initialized())
        codec=TritonCodec()
        # Real @triton.jit code executes against CPU memory under interpreter.
        for rows,hidden,topk,dtype in ((0,32,3,torch.int32),(1,32,3,torch.int64),
                                       (3,96,6,torch.int32),(2,4096,8,torch.int64)):
            spec=((hidden,torch.uint8),(hidden//32,torch.uint8),(topk,torch.float32),(topk,dtype))
            source=[]
            for index,(width,dt) in enumerate(spec):
                x=torch.empty((rows,width),dtype=dt)
                raw=x.view(torch.uint8)
                raw.copy_(torch.arange(raw.numel(),dtype=torch.int64).reshape(raw.shape).add_(index*59).to(torch.uint8))
                source.append(x)
            layout=p.Layout.make(hidden,topk,source[-1].element_size())
            packed=codec.pack(tuple(source),layout)
            unpacked=codec.unpack(packed,layout,tuple(source))
            expected=p.pack_reference([list(map(bytes,x.view(torch.uint8).tolist())) for x in source],layout)
            self.assertEqual(list(map(bytes,packed.tolist())),expected)
            for a,b in zip(source,unpacked):
                self.assertTrue(torch.equal(a.view(torch.uint8),b.view(torch.uint8)))
                self.assertTrue(b.is_contiguous())
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_source_pins_and_interface(self):
        root=HERE.parents[1]/"venvs/vllm-nightly-be47189f3/lib/python3.12/site-packages/vllm/distributed/device_communicators"
        for name,expected in p.EXPECTED.items():
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),expected)
        actual=ast.parse((root/"all2all.py").read_text())
        cls=next(x for x in actual.body if isinstance(x,ast.ClassDef) and x.name=="AgRsAll2AllManager")
        func=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=="dispatch")
        self.assertEqual([a.arg for a in func.args.args],
                         ["self","hidden_states","topk_weights","topk_ids","is_sequence_parallel","extra_tensors"])
        candidate=ast.parse(Path(p.__file__).read_text())
        calls=[n for n in ast.walk(candidate) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="all_gatherv"]
        self.assertEqual(len(calls),1)
        for name in ("packed_transport.py","triton_codec.py","verify_cpu.py"):
            ast.parse((HERE/name).read_text())

if __name__=="__main__":
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Contract))
    import torch
    evidence={"passed":result.wasSuccessful(),"tests":result.testsRun,
              "cuda_initialized":torch.cuda.is_initialized(),"gpu_qualified":False,
              "actual_triton_interpreter":True,"native_dispatch_hook_executed_with_CPU_transport":True,
              "source_sha256":{name:hashlib.sha256((HERE/name).read_bytes()).hexdigest()
                               for name in ("packed_transport.py","triton_codec.py","verify_cpu.py")}}
    path=HERE/("cpu-evidence-"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")+".json")
    path.write_text(json.dumps(evidence,indent=2)+"\n")
    print(json.dumps({"evidence":str(path),**evidence},indent=2))
    raise SystemExit(0 if result.wasSuccessful() and not torch.cuda.is_initialized() else 1)

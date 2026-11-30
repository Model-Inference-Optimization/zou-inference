"""CPU contracts for packet selection, asynchronous ownership and graph boundary."""
from __future__ import annotations
from types import SimpleNamespace as NS
from pathlib import Path
import importlib.util
import sys
import unittest
p=Path(__file__).with_name("worker_bootstrap.py")
s=importlib.util.spec_from_file_location("packet_worker_bootstrap_cpu",p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

class Contract(unittest.TestCase):
    def test_inert_import_and_default_off(self):
        self.assertNotIn("torch",sys.modules)
        self.assertEqual(m.install(),{"installed":False,"reason":"default_off"})
    def test_selection_before_quantization(self):
        rows=m.selected_rows("128,512")
        gate=lambda mapping,n:n==128
        self.assertFalse(m.want_packet(None,"map",gate,rows))
        self.assertTrue(m.want_packet(NS(get_chunk_sizes_across_dp_rank=lambda:[32]*4),"map",gate,rows))
        self.assertFalse(m.want_packet(NS(get_chunk_sizes_across_dp_rank=lambda:[8192]*4),"map",gate,rows))
        for text in ("","0","-1","513"):
            with self.assertRaises(ValueError):m.selected_rows(text)
    def setup_chain(self,capturing=False):
        log=[]
        t=NS(cuda=NS(is_current_stream_capturing=lambda:capturing))
        q,scale,w,ids=object(),object(),object(),object()
        class Receipt:
            def __init__(self,operation,inputs):self.operation,self.inputs=operation,inputs
            def receive(self):log.append("receive");return self.operation()
        group=NS()
        comm=NS(all_gatherv=lambda packet,dim,sizes:log.append(("all_gatherv",packet,dim,sizes)) or "gathered")
        manager=NS(_get_comm_group=lambda sequence_parallel:comm,_get_sizes=lambda n,g:[32]*4)
        group.device_communicator=NS(all2all_manager=manager)
        def enqueue(operation,inputs,device):
            log.append(("enqueue",inputs,device));return Receipt(operation,inputs)
        overlay=NS(_B=NS(torch=t),_ensure_agrs=lambda owner:group,_enqueue=enqueue,
                   _callbacks=lambda receipt,receive:(receipt,receive))
        producer=NS(quantize_packet=lambda a,weights,route:log.append("quant") or "packet")
        layout=NS(make=lambda h,k,id_bytes:NS(views=lambda packet:(q,scale,w,ids)))
        context=lambda:NS(dp_metadata=NS(get_chunk_sizes_across_dp_rank=lambda:[32]*4))
        owner=NS(_lora_context=None,is_sequence_parallel=False)
        a=NS(shape=(32,4096),device="CPU-surrogate")
        weights=NS(shape=(32,6));route=NS(element_size=lambda:4)
        mapping=NS(numel=lambda:256)
        return NS(log=log,overlay=overlay,producer=producer,layout=layout,context=context,
                  owner=owner,a=a,w=weights,ids=route,mapping=mapping,
                  expected=(q,scale,None,ids,w))
    def test_async_receipt_owns_packet_until_receive(self):
        c=self.setup_chain()
        original=lambda *args:"fallback"
        fn=m.make_prepare_async(original,None,c.overlay,c.producer,c.layout,lambda *args:True,c.context,{128})
        receipt,receive=fn(c.owner,c.a,c.w,c.ids,256,c.mapping,False,None,True)
        self.assertEqual(c.log[0],"quant")
        self.assertEqual(c.log[1][0],"enqueue")
        self.assertEqual(receipt.inputs[-1],"packet")
        self.assertEqual(receive(),c.expected)
        self.assertEqual(c.log[2],"receive")
        self.assertEqual(c.log[3][0],"all_gatherv")
    def test_capture_never_enqueues_external_event(self):
        c=self.setup_chain(capturing=True)
        sync_calls=[]
        sync=lambda *args:sync_calls.append(args) or "same-stream-result"
        fn=m.make_prepare_async(None,sync,c.overlay,c.producer,c.layout,lambda *args:True,c.context,{128})
        hook,receive=fn(c.owner,c.a,c.w,c.ids,256,c.mapping,False,None,True)
        self.assertIsNone(hook);self.assertEqual(receive(),"same-stream-result")
        self.assertEqual(len(sync_calls),1);self.assertEqual(c.log,[])
    def test_unknown_plan_or_missing_defer_falls_back_before_packet(self):
        c=self.setup_chain()
        original=lambda *args:"native"
        for gate,defer in ((False,True),(True,False)):
            fn=m.make_prepare_async(original,None,c.overlay,c.producer,c.layout,lambda *args:gate,c.context,{128})
            self.assertEqual(fn(c.owner,c.a,c.w,c.ids,256,c.mapping,False,None,defer),"native")
        self.assertEqual(c.log,[])
    def test_unsupported_semantics_fail_before_quant(self):
        c=self.setup_chain()
        fn=m.make_prepare_async(None,None,c.overlay,c.producer,c.layout,lambda *args:True,c.context,{128})
        with self.assertRaises(ValueError):fn(c.owner,c.a,c.w,c.ids,256,c.mapping,True,None,True)
        with self.assertRaises(ValueError):fn(c.owner,c.a,c.w,c.ids,255,c.mapping,False,None,True)
        self.assertEqual(c.log,[])

if __name__=="__main__": unittest.main(verbosity=2)

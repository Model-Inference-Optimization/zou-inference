"""CPU-only composition regression checks; no Torch, network or model use."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch
NS=types.SimpleNamespace
P=Path(__file__).with_name("extension.py")
class Tests(unittest.TestCase):
    def load(self, cap_bytes=256*1024**2, extra=2*1024**3):
        events=[]
        class Parent:
            def init_worker_extension(self):events.append("complete-parent")
        cap=types.ModuleType("task4_indexer_call_cap.indexer_call_cap")
        cap.CAP_BYTES=cap_bytes;cap.SOURCE_PINS={"mock.mla":"a","mock.sparse":"b"}
        cap.capped_rows=lambda width,budget:min(budget,cap_bytes)//(4*((width+255)//256*256))
        shared=cap.capped_rows
        refs={n:NS(dense_logits_rows=shared) for n in cap.SOURCE_PINS}
        def install():
            if any(v.dense_logits_rows is not shared for v in refs.values()):raise RuntimeError("Reference drift")
            return dict(active=True,cap_bytes=cap_bytes)
        cap.install=install;cap.verify_source_pin=lambda module,sha:None
        def reserve():events.append("exact-reserve");return dict(active=True,extra_reserve_bytes=extra)
        parent=types.ModuleType("task4_qnorm_inplace_20261121.extension");parent.QnormInplaceWorkerExtension=Parent
        cappkg=types.ModuleType("task4_indexer_call_cap");cappkg.indexer_call_cap=cap
        rpkg=types.ModuleType("task4_transient_reserve_next.reserve");rpkg.install=reserve
        with patch.dict(sys.modules,{parent.__name__:parent,cappkg.__name__:cappkg,rpkg.__name__:rpkg}):
            spec=importlib.util.spec_from_file_location("screen_extension",P);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.importlib=NS(import_module=lambda name:refs[name])
        obj=module.Cap256ReserveWorkerExtension();obj.vllm_config=NS(parallel_config=NS(data_parallel_rank=2))
        return obj,events,refs
    def env(self):return patch.dict(os.environ,{"TASK4_INDEXER_CAP256_SCREEN":"1","TASK4_LAUNCH_GENERATION":"a"*32},clear=True)
    def test_order_and_status(self):
        obj,events,refs=self.load()
        with self.env(),contextlib.redirect_stderr(io.StringIO()):obj.init_worker_extension();status=obj.task4_indexer_call_cap_status()
        self.assertEqual(events,["complete-parent","exact-reserve"])
        self.assertEqual(status["effective_cap_bytes"],268435456);self.assertEqual(status["data_parallel_rank"],2)
    def test_cap128_conflict_rejected_before_parent(self):
        obj,events,refs=self.load()
        with self.env(),patch.dict(os.environ,{"TASK4_INDEXER_CAP128":"1"}),self.assertRaisesRegex(RuntimeError,"Do not compose"):obj.init_worker_extension()
        self.assertEqual(events,[])
    def test_wrong_original_cap_rejected(self):
        obj,events,refs=self.load(cap_bytes=128*1024**2)
        with self.env(),self.assertRaisesRegex(RuntimeError,"Original cap256"):obj.init_worker_extension()
        self.assertEqual(events,["complete-parent"])
    def test_wrong_reserve_rejected(self):
        obj,events,refs=self.load(extra=0)
        with self.env(),self.assertRaisesRegex(RuntimeError,"exact2GiB"):obj.init_worker_extension()
    def test_live_reference_drift_rejected(self):
        obj,events,refs=self.load()
        with self.env(),contextlib.redirect_stderr(io.StringIO()):obj.init_worker_extension()
        refs["mock.sparse"].dense_logits_rows=lambda *args:1
        with self.env(),self.assertRaisesRegex(RuntimeError,"Reference drift"):obj.task4_indexer_call_cap_status()
    def test_reserve_status_does_not_repeat_parent(self):
        obj,events,refs=self.load()
        with self.env():status=obj.task4_transient_reserve_status()
        self.assertEqual(events,["exact-reserve"]);self.assertEqual(status["extra_reserve_bytes"],2147483648)
if __name__=="__main__":unittest.main(verbosity=2)

"""CPU contracts for coherent async/source-FP8 child; no GPU imports."""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import ast
import importlib.util
import json
import sys
import tempfile
import unittest
from threading import Lock

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from packetdbo import dispatch
import build_config
import run_gate


class CPU(unittest.TestCase):
    def test_output_round_real_threadpool_invokes_callable_and_keeps_zero_cache(self):
        # Regression for actual dict-not-callable failure: use real futures,
        # mock only HTTP, and assert each rank's exact request was sent.
        seen=[];lock=Lock()
        class Response:
            def __init__(self,body):self.body=body
            def __enter__(self):return self
            def __exit__(self,*args):return False
            def read(self):return json.dumps(self.body).encode()
        def request(req,timeout):
            body=json.loads(req.data)
            with lock:seen.append((body,req.headers,timeout))
            return Response(dict(usage=dict(prompt_tokens=len(body['prompt']),completion_tokens=128,
                prompt_tokens_details=dict(cached_tokens=0)),choices=[dict(finish_reason='length',token_ids=list(range(128)))]))
        selected=[dict(rank=rank,label='row'+str(rank),tokens=[rank+1]*7)for rank in range(4)]
        with tempfile.TemporaryDirectory()as tmp,patch.object(run_gate,'urlopen',request):
            result=run_gate.output_round(Path(tmp),selected,'test')
            raw=[json.loads(line)for line in(Path(tmp)/'output-native-dbo-test/requests.jsonl').read_text().splitlines()]
        self.assertEqual(set(result),{x['label']for x in selected})
        self.assertEqual(len(seen),4);self.assertEqual(len(raw),4)
        self.assertTrue(all(x['ok']and len(x['token_ids'])==128 for x in raw))
        for body,headers,timeout in seen:
            self.assertEqual(body['max_tokens'],128);self.assertTrue(body['ignore_eos'])
            self.assertEqual((body['temperature'],body['seed']),(0,42))
            self.assertFalse(body['stream']);self.assertTrue(body['return_token_ids'])
            self.assertEqual(timeout,600)

    def test_source_no_GPU_import_and_exact_qualified_consumers(self):
        import hashlib
        gate=Path('/tmp/agentx2000-packet-gate')
        for path in ROOT.rglob('*.py'):ast.parse(path.read_text(),filename=str(path))
        for module in('torch','vllm','cutlass','cuda','triton'):self.assertNotIn(module,sys.modules)
        for prefix in('reentry_packet','reentry_fp8'):
            for path in (ROOT/prefix).glob('*.py'):
                self.assertEqual(path.read_bytes(),(gate/prefix/path.name).read_bytes())

    def test_packet_shapes_selected_but_unknown_plan_native(self):
        ptr=NS(data_ptr=lambda:1717)
        dispatch._GATES[1717]={192:'deterministic_grouped128'}
        self.assertTrue(dispatch._want(ptr,192))
        self.assertFalse(dispatch._want(ptr,193))
        self.assertFalse(dispatch._want(None,192))
        self.assertFalse(dispatch._want(ptr,None))
        dispatch._GATES.clear()

    def test_async_unknown_fallback_preserves_call(self):
        seen=[]
        def original(*args):seen.append(args);return 'original'
        fn=dispatch.make_prepare_async(original,None,None,None,None,None,
            lambda:NS(dp_metadata=None))
        args=(object(),'a','weights','ids',256,None,False,'quant',True)
        self.assertEqual(fn(*args),'original');self.assertEqual(seen,[args])

    def test_async_receipt_wait_and_keepalive_preserved(self):
        ptr=NS(data_ptr=lambda:1313,numel=lambda:256)
        dispatch._GATES[1313]={999:'deterministic_grouped128'}
        ready=NS(dp_metadata=NS(get_chunk_sizes_across_dp_rank=lambda:[249,250,250,250]))
        a=NS(device='device',shape=(249,4096));owner=NS(_lora_context=None,is_sequence_parallel=False)
        calls=[]
        class Receipt:
            def receive(self):calls.append('receive');return 'Q','W','I',['S']
        group=NS(dispatch=lambda *a,**kw:None)
        overlay=NS(_B=NS(torch=NS(cuda=NS(is_current_stream_capturing=lambda:False))),
            _ensure_agrs=lambda owner:group,
            _enqueue=lambda op,keep,device:(calls.append(('keep',keep,device))or Receipt()),
            _callbacks=lambda pending,receive:('yield',receive))
        fn=dispatch.make_prepare_async(None,None,overlay,None,lambda a:('q','s'),None,lambda:ready)
        hook,receive=fn(owner,a,'w','i',256,ptr,False,'quant',True)
        self.assertEqual(hook,'yield');self.assertNotIn('receive',calls)
        self.assertEqual(receive(),('Q','S',None,'I','W'));self.assertEqual(calls[-1],'receive')
        self.assertEqual(calls[0][1],(a,'q','s','w','i'))
        dispatch._GATES.clear()

    def test_explicit_dbo_config_startup_and_stream_overlay_off(self):
        with tempfile.TemporaryDirectory()as tmp:
            parent=Path(tmp);cfg=dict(id='run',argv=['python','old-entry','serve','--worker-extension-cls','nativedbo.worker.NativeDBOWorker','--enable-dbo'],environment={'PYTHONPATH':str(build_config.W/'ep-native-deterministic-v2')+':'+str(build_config.W/'ep-deterministic-regquant-v1'),'VLLM_DBO_COMM_SMS':'0','TASK4_NATIVE_DBO':'1','TASK4_NATIVE_DBO_SHA256':'parent','TASK4_MOE_STREAMS':'1','TASK4_MOE_ADMISSION_RECEIPT':'old'},provenance={})
            (parent/'build_config.py').write_text('import json\ndef build(*args):return json.loads('+repr(json.dumps(cfg))+')\n')
            with patch.object(build_config,'PARENT',parent),patch.object(build_config,'sha',lambda p:'sha'):
                out=build_config.build('run','p','d','f','a','g')
            self.assertEqual(out['argv'][1],str(build_config.PACKAGE/'entry.py'))
            self.assertEqual(out['argv'][out['argv'].index('--worker-extension-cls')+1],'packetdbo.worker.PacketDBOWorker')
            self.assertNotIn('TASK4_MOE_STREAMS',out['environment'])
            self.assertNotIn('TASK4_NATIVE_DBO',out['environment'])
            self.assertEqual(out['environment']['TASK4_PACKET_DBO_CONFIG_COMPAT'],'1')
            self.assertEqual(out['environment']['TASK4_PACKET_OPERATOR_GATE'],'g')
            self.assertEqual(out['environment']['VLLM_DBO_COMM_SMS'],'0')
            paths=out['environment']['PYTHONPATH'].split(':')
            self.assertLess(paths.index(str(build_config.W/'ep-native-deterministic-v2')),paths.index(str(build_config.W/'ep-deterministic-regquant-v1')))

    def test_finalize_storage_copies_and_fullroute_thresholds(self):
        parent=Path('/tmp/agentx2000-native-dbo-v4/nativedbo')
        for name in('agrs.py','aligned.py','zero_query.py','selectors.py','status_kernel.py'):
            self.assertEqual((ROOT/'packetdbo'/name).read_bytes(),(parent/name).read_bytes())
        text=(ROOT/'packetdbo/dispatch.py').read_text()
        self.assertIn('cls.finalize_async is finalize_async',text)
        self.assertIn('cls._allocate_combine_input is allocate',text)
        self.assertIn('metric["relative_l2"] <= .03',text)
        self.assertIn('metric["cosine"] >= .999',text)
        self.assertIn('return overlay._callbacks(pending, receive)',text)
        self.assertIn('super().apply(',text)


if __name__=='__main__':unittest.main()

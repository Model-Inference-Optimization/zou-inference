"""Source/geometry-only checks; never imports torch/vLLM/CUDA."""
import ast
from pathlib import Path
import tempfile,json
import unittest
from decode_contracts import width_bound,receipt,KERNEL_SHA

ROOT=Path(__file__).parent
SRC=Path('/tmp/agentx2000-dense-determinism-src/vllm/v1/attention/backends/mla/indexer.py')


class Tests(unittest.TestCase):
    def test_c4_host_is_uncompressed_while_rows_are_compressed(self):
        text=SRC.read_text()
        self.assertIn('max_seq_len=common_attn_metadata.max_seq_len',text)
        self.assertIn('seq_lens //= self.compress_ratio',text)
        self.assertIn('seq_lens // self.compress_ratio',text)
        for host,want in [(0,1),(1,1),(2051,512),(2052,513),(65536,16384),(131072,32768),(262144,65536),(327680,81920)]:
            self.assertEqual(width_bound(81920,host),want)
        self.assertEqual(width_bound(1024,131072),1024)
    def test_no_last_real_column_omitted(self):
        for host in range(1,327681,17):
            bound=width_bound(81920,host)
            self.assertGreaterEqual(bound,host//4)
        for args in [(81921,10),(81920,327681),(0,10),(81920,-1)]:
            with self.assertRaises(RuntimeError):width_bound(*args)
    def test_same_passed_jit_body_and_new_extended_gate(self):
        import hashlib
        p=Path('/tmp/agentx2000-stable-tie-v2/kernel.py')
        self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),KERNEL_SHA)
        s=(ROOT/'repair.py').read_text()
        self.assertIn('if width<=65536:return kernel.repair',s)
        self.assertIn('kernel._repair[(n,)]',s)
        self.assertIn('triton.next_power_of_2(width)',s)
    def test_native_original_once_before_repair(self):
        s=(ROOT/'decode_runtime.py').read_text()
        self.assertEqual(s.count('result=original(self,logits,seq_lens,next_n,output,topk_tokens,max_seq_len)'),1)
        self.assertLess(s.index('result=original('),s.index('repair(kernel,logits[:,:bound]'))
        self.assertIn('seq_lens.numel()==n',s)
        hot=s.split('def call(self,',1)[1].split('call._task4_stable_decode',1)[0]
        for bad in ['.cpu(','.item(','.tolist(','.zeros(','.empty(','.synchronize(']:self.assertNotIn(bad,hot)
    def test_stream_private_prealloc_and_sticky_validation(self):
        s=(ROOT/'decode_runtime.py').read_text()
        self.assertIn('SLOTS=8',s);self.assertIn('zero_starts=torch.zeros((SLOTS,ROWS)',s)
        self.assertIn('scratch[slot,:n]',s);self.assertIn('zero_starts[slot,:n]',s)
        self.assertIn('validation_started',s);self.assertIn('Begin once only',s)
        self.assertIn("s['startup']=before",s)
    def test_receipt_requires81920_and_private_graphs(self):
        with tempfile.TemporaryDirectory()as td:
            p=Path(td)/'receipt.json'
            good=dict(status='stable-decode-primitive-passed',passed=True,parent_kernel_sha256=KERNEL_SHA,
                fullwidth81920_tested=True,fullwidth81920_graph_tested=True,bound_violation_failed=True,dynamic_rowends_graph_tested=True,
                model_integrated=False,formal_eligible=False,cases=18,two_private_graph_streams=True,
                checks=[dict(exact_oracle=True,guards=True,last_real_column_retained=True)for _ in range(18)])
            p.write_text(json.dumps(good));self.assertEqual(receipt(p)['path'],str(p))
            for field in ['fullwidth81920_tested','two_private_graph_streams','passed']:
                bad=dict(good);bad[field]=False;p.write_text(json.dumps(bad))
                with self.assertRaises(RuntimeError):receipt(p)
    def test_gate_inert_and_no_service_actions(self):
        s=(ROOT/'gate.py').read_text();tree=ast.parse(s)
        imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
        self.assertFalse(any(isinstance(n,ast.Import)and any(x.name in('torch','vllm')for x in n.names)for n in imports))
        for bad in ['requests.','Popen','ssh ','kill(']:self.assertNotIn(bad,s)
        self.assertIn('fullwidth81920_tested=True',s)
        self.assertIn('last_real_column_retained=True',s)
        self.assertIn('bound_violation_failed=True',s)
        self.assertIn('dynamic_rowends_graph_tested=True',s)
        runtime=(ROOT/'decode_runtime.py').read_text()
        self.assertIn('bound=logits.shape[1]',runtime)
    def test_builder_preserves_parent_namespace_and_scope(self):
        s=(ROOT/'build_config.py').read_text()
        self.assertIn("saved=sys.modules.get('contracts')",s)
        self.assertIn("argv[i]='worker.StableDecodeWorker'",s)
        self.assertIn('mod.build(run_id,prefill_gate)',s)
        self.assertNotIn("cfg['argv']=",s)


if __name__=='__main__':unittest.main()

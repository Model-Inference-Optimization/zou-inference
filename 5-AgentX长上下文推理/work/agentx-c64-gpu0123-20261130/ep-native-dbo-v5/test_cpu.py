from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace as NS
import ast,hashlib,importlib.util,json,sys,tempfile,unittest
from unittest.mock import patch
import build_config

HERE=Path(__file__).resolve().parent


class NativeDBOCPU(unittest.TestCase):
    def test_all_sources_parse_without_GPU_imports(self):
        for p in HERE.rglob('*.py'):ast.parse(p.read_text())
        for name in('torch','cuda','vllm','cutlass','triton'):self.assertNotIn(name,sys.modules)
    def test_original_reviewed_agrs_alignment_zeroquery_copies_identical(self):
        pairs=[('agrs.py','agrs_async_nightly-agrs_async_nightly.py'),('aligned.py','stream-dbo_varlen_research-aligned_inputs.py'),('zero_query.py','stream-dbo_varlen_research-zero_query_nightly.py')]
        for own,original in pairs:self.assertEqual((HERE/'nativedbo'/own).read_bytes(),(Path('/tmp/agentx2000-newtrace/source')/original).read_bytes())
    def test_fresh_worker_explicit_dbo_no_old_init_or_config_spoof(self):
        s=(HERE/'nativedbo/worker.py').read_text();tree=ast.parse(s);cls=next(x for x in tree.body if isinstance(x,ast.ClassDef))
        self.assertFalse(cls.bases);self.assertIn('p.enable_dbo and p.num_ubatches==2',s)
        self.assertNotIn('super().init_worker_extension',s);self.assertNotIn('p.enable_dbo=False',s)
        for call in('integration.install()','agrs.install()','aligned.install()','zero_query.install()','fc1.install(self)','runtime.install(self'):
            self.assertIn(call,s)
        self.assertLess(s.index('fc1.install(self)'),s.index('runtime.install(self'))
    def test_selector_native_once_exact_repair_primitives_private_storage(self):
        s=(HERE/'nativedbo/selectors.py').read_text();tree=ast.parse(s)
        for name,call in[('prefill','native_prefill'),('decode','native_decode')]:
            node=next(x for x in ast.walk(tree)if isinstance(x,ast.FunctionDef)and x.name==name)
            self.assertEqual(sum(isinstance(x,ast.Call)and isinstance(x.func,ast.Name)and x.func.id==call for x in ast.walk(node)),1)
            forbidden={'cpu','item','tolist','synchronize'}
            self.assertFalse(any(isinstance(x,ast.Call)and isinstance(x.func,ast.Attribute)and x.func.attr in forbidden for x in ast.walk(node)))
        self.assertIn("for mode in('prefill','decode')",s);self.assertIn('torch.full((SLOTS,ROWS*4+2*GUARD)',s)
        self.assertIn('primitive.repair(logits,starts,ends,output,status)',s);self.assertIn('primitive._repair[(rows,)]',s)
    def test_builder_native2dbo_receipts_and_unchanged_core_shape(self):
        with tempfile.TemporaryDirectory()as tmp:
            parent=Path(tmp)/'parent';parent.mkdir();package=Path(tmp)/'own';package.mkdir()
            (parent/'decode_contracts.py').write_text('FLAG=True\n')
            cfg=dict(id='run',argv=['serve','--worker-extension-cls','worker.StableDecodeWorker','--gpu-memory-utilization','0.86','--max-num-batched-tokens','8576','--speculative-config','{"method":"dspark","num_speculative_tokens":5}'],environment={'PYTHONPATH':'native','CUDA_VISIBLE_DEVICES':'0,1,2,3'},provenance={})
            (parent/'build_config.py').write_text('import json\ndef build(run,prefill,decode):\n return json.loads('+repr(json.dumps(cfg))+')\n')
            with patch.object(build_config,'PARENT',parent),patch.object(build_config,'PACKAGE',package),patch.object(build_config,'sha',lambda p:'actual-sha'):
                got=build_config.build('run','realprefill','realdecode','realfc1','realadmission')
            argv=got['argv'];env=got['environment'];self.assertIn('--enable-dbo',argv);self.assertEqual(argv[argv.index('--dbo-decode-token-threshold')+1],'256')
            self.assertEqual(argv[argv.index('--max-num-batched-tokens')+1],'8576');self.assertEqual(env['TASK4_EP_DIAG_FC1_GATE'],'realfc1')
            self.assertEqual(env['TASK4_MOE_ADMISSION_RECEIPT'],'realadmission');self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0,1,2,3')
    def test_controller_bound_output_and_allrank_status_no_false_scope(self):
        s=(HERE/'run_gate.py').read_text();self.assertIn('for rank in range(4)',s);self.assertIn('max_tokens=128',s)
        self.assertIn('long_output1024_qualified=False',s);self.assertIn('prefix_qualified=False',s)
        self.assertIn('ActualmovedMoE lanes must execute',s);self.assertIn("require(a==b",s)


if __name__=='__main__':unittest.main()

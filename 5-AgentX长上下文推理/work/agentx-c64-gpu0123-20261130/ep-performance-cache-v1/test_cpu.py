"""Meaningful CPU composition tests, no GPU/runtime imports or live resources."""
import ast,copy,hashlib,importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import contracts,wrapper
HERE=Path(__file__).resolve().parent
class Cache(unittest.TestCase):
 def pair(self):
  pins=dict(package=str(wrapper.PACKET),manifest_sha256=wrapper.PACKET_SHA,manifest_env='TASK4_PACKET_DBO_SHA256',worker='packetdbo.worker.PacketDBOWorker',entry=str(wrapper.PACKET/'entry.py'),compat=str(wrapper.PACKET/'config_compat.py'),compat_sha256=wrapper.PACKET_COMPAT_SHA,source_pins={str(wrapper.PACKET/'manifest.json'):wrapper.PACKET_SHA})
  run='agentx-2000-perf-cache-CPU';cfg=dict(id=run,gpu_ids=[0,1,2,3],argv=['python',pins['entry'],'serve','official0731','--worker-extension-cls',pins['worker'],'--max-num-seqs','32','--max-num-batched-tokens','8576','--kv-offloading-size','96','--gpu-memory-utilization','0.82','--speculative-config','{"method":"dspark","num_speculative_tokens":5}','--enable-dbo','--enable-expert-parallel'],environment=dict(PYTHONPATH=str(wrapper.PACKET)+':/same/exact/providers',CUDA_VISIBLE_DEVICES='0,1,2,3',VLLM_DBO_COMM_SMS='0',TASK4_PACKET_DBO='1',TASK4_PACKET_DBO_CONFIG_COMPAT='1',TASK4_PACKET_DBO_SHA256=wrapper.PACKET_SHA,TASK4_LAUNCH_GENERATION=run,TASK4_WORKLOAD_SNAPSHOT_ROOT=str(contracts.T/'results'/run/'workload-snapshots')),provenance=dict(packet='retained'))
  return cfg,pins
 def test_base_packet_worker_and_math_preserved(self):
  cfg,pins=self.pair();before=copy.deepcopy(cfg);bp=copy.deepcopy(pins)
  with patch.object(wrapper,'verify_base'):out=wrapper.apply_cache(cfg,pins)
  self.assertEqual(cfg,before);self.assertEqual(pins,bp);self.assertEqual(out['argv'][2:len(cfg['argv'])],cfg['argv'][2:])
  self.assertEqual(out['argv'][out['argv'].index('--worker-extension-cls')+1],pins['worker'])
  for k,v in cfg['environment'].items():
   if k!='PYTHONPATH':self.assertEqual(out['environment'][k],v)
  self.assertNotIn('TASK4_NATIVE_DBO_SHA256',out['environment']);self.assertEqual(json.loads(out['environment']['TASK4_CACHE_BASEPINS']),pins)
  self.assertEqual(out['environment']['PYTHONPATH'],str(contracts.PACKAGE)+':'+cfg['environment']['PYTHONPATH'])
 def test_actual_integrated_worker_allowed_without_native_identity_faking(self):
  cfg,pins=self.pair();pins.update(worker='perfcore.worker.PerformanceWorker',entry=str(contracts.W/'ep-performance-core-v1/entry.py'),compat=str(contracts.W/'ep-performance-core-v1/config_compat.py'),package=str(contracts.W/'ep-performance-core-v1'),manifest_env='TASK4_PERFORMANCE_CORE_SHA256');cfg['argv'][1]=pins['entry'];cfg['argv'][cfg['argv'].index('--worker-extension-cls')+1]=pins['worker'];cfg['environment'][pins['manifest_env']]=pins['manifest_sha256']
  with patch.object(wrapper,'verify_base'):out=wrapper.apply_cache(cfg,pins)
  self.assertEqual(out['argv'][out['argv'].index('--worker-extension-cls')+1],pins['worker']);self.assertEqual(out['provenance']['performance_cache']['worker_unchanged'],pins['worker'])
 def test_wrong_worker_or_manifest_or_legacy_env_rejected(self):
  for kind in('worker','manifest','legacy'):
   cfg,pins=self.pair()
   if kind=='worker':cfg['argv'][cfg['argv'].index('--worker-extension-cls')+1]='nativedbo.worker.NativeDBOWorker'
   elif kind=='manifest':cfg['environment']['TASK4_PACKET_DBO_SHA256']='fake'
   else:cfg['environment']['TASK3_ENABLE_B12X_EP_RESEARCH']='1'
   with patch.object(wrapper,'verify_base'),self.assertRaises(RuntimeError):wrapper.apply_cache(cfg,pins)
 def test_real_package_source_and_compat_pinned_no_empty_transitive_receipts(self):
  with tempfile.TemporaryDirectory()as t:
   root=Path(t);pkg=root/'actual';pkg.mkdir();compat=pkg/'config_compat.py';compat.write_text('def install():pass\n');entry=pkg/'entry.py';entry.write_text('pass\n');receipt=root/'receipt.json';receipt.write_text('{"passed":true}')
   manifest=pkg/'manifest.json';manifest.write_text(json.dumps(dict(files={p.name:contracts.sha(p)for p in(compat,entry)})))
   pins=dict(package=str(pkg),manifest_sha256=contracts.sha(manifest),manifest_env='TASK4_ACTUAL_SHA256',worker='actual.Worker',entry=str(entry),compat=str(compat),compat_sha256=contracts.sha(compat),source_pins={str(receipt):contracts.sha(receipt)})
   with patch.object(contracts,'W',root):
    self.assertIn(str(compat),contracts.verify_base(pins));empty=dict(pins,source_pins={})
    with self.assertRaisesRegex(RuntimeError,'transitive'):contracts.verify_base(empty)
    compat.write_text('def install():raise RuntimeError()\n')
    with self.assertRaisesRegex(RuntimeError,'drift'):contracts.verify_base(pins)
 def test_original_cpu_sources_byteidentical_and_no_model_init(self):
  original=Path('/tmp/agentx2000-native-cache-v1')
  for name in('modules.py','startup.py','external-sources.json','prior-cache-config.json'):self.assertEqual((HERE/name).read_bytes(),(original/name).read_bytes())
  entry=(HERE/'entry.py').read_text();self.assertLess(entry.index('compat.install()'),entry.index('startup.install()'));self.assertLess(entry.index('startup.install()'),entry.index('from vllm.entrypoints.cli.main'))
  self.assertNotIn('from nativedbo',entry);self.assertNotIn('import config_compat',entry);self.assertIn("base['compat']",entry)
  for p in HERE.glob('*.py'):
   tree=ast.parse(p.read_text())
   self.assertFalse(any(isinstance(n,ast.FunctionDef)and n.name=='init_worker_extension'for n in ast.walk(tree)))
   self.assertFalse(any(isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)and n.func.attr=='run_path'for n in ast.walk(tree)))
 def test_packet_descriptor_exact_real_source(self):
  local=Path('/tmp/agentx2000-packet-service-v4');self.assertEqual(contracts.sha(local/'manifest.json'),wrapper.PACKET_SHA);self.assertEqual(contracts.sha(local/'config_compat.py'),wrapper.PACKET_COMPAT_SHA)
  spec=importlib.util.spec_from_file_location('_cpu_actual_packet_compat',local/'config_compat.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  self.assertIn('packetdbo.worker.PacketDBOWorker',m.INJECTION);self.assertNotIn('nativedbo.worker.NativeDBOWorker',m.INJECTION)
  for name in('torch','vllm','cuda','triton','cutlass'):self.assertNotIn(name,sys.modules)
if __name__=='__main__':unittest.main()

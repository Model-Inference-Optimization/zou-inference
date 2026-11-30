"""CPU tests for the published AgentX service configuration."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('agentx_peak_launcher_tests', HERE / 'launch_peak.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
ROOT = HERE.parent


class PeakTests(unittest.TestCase):
    def test_exact_tuning_with_new_output_paths(self):
        config = json.loads((ROOT / 'configs' / (launch.NAME + '.json')).read_text())
        plan = launch.plan(ROOT, 8123, 'cpu-1577-test')
        source = config['argv']
        self.assertEqual(len(source), len(plan['argv']))
        allowed = {'--host', '--port', '--profiler-config', '--kv-transfer-config'}
        for index, (old, new) in enumerate(zip(source, plan['argv'])):
            if old != new:
                self.assertGreater(index, 0)
                self.assertIn(source[index - 1], allowed)
        env_changes = {'CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'PATH', 'LD_LIBRARY_PATH',
                       'CPATH', 'LANG', 'TZ', 'TASK4_LAUNCH_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_ROOT',
                       'TASK4_WORKLOAD_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_DIR'}
        for key in config['environment'].keys() | plan['environment'].keys():
            if config['environment'].get(key) != plan['environment'].get(key):
                self.assertIn(key, env_changes)
        self.assertIn('/nativepv:', plan['environment']['PYTHONPATH'])
        self.assertIn('/negative-lookup:', plan['environment']['PYTHONPATH'])
        original = json.loads(source[source.index('--kv-transfer-config') + 1])
        new = json.loads(plan['argv'][source.index('--kv-transfer-config') + 1])
        tier = new['kv_connector_extra_config']['secondary_tiers'][0]
        oldtier = original['kv_connector_extra_config']['secondary_tiers'][0]
        self.assertTrue(tier['root_dir'].endswith('/published-runs/cpu-1577-test/shared-kv'))
        self.assertEqual(tier['root_dir'], tier['backpressure']['root_dir'])
        tier['root_dir'] = oldtier['root_dir']
        tier['backpressure']['root_dir'] = oldtier['backpressure']['root_dir']
        self.assertEqual(new, original)
        self.assertFalse(Path(plan['run_directory']).exists())
        self.assertFalse(plan['gpu_probed'])

    def test_bad_port_and_run_name(self):
        for port in [80, 65536]:
            with self.assertRaises(ValueError):
                launch.plan(ROOT, port, 'cpu-1577-test')
        for name in ['../bad', 'bad/name']:
            with self.assertRaises(ValueError):
                launch.plan(ROOT, 8123, name)

    def test_execution_requires_container(self):
        with self.assertRaises(RuntimeError):
            launch.execute(ROOT, launch.plan(ROOT, 8123, 'cpu-1577-test'))

    def test_raw_result(self):
        result = launch.audit.verify(ROOT)
        self.assertEqual(result['formal_requests'], 2287)
        self.assertEqual(result['successful_requests'], 2284)
        self.assertEqual(result['window_tokens'], 1892999)
        self.assertAlmostEqual(result['window_tok_s'], 1577.4991666666667)
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('vllm', sys.modules)


if __name__ == '__main__':
    unittest.main()

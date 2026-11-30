"""CPU checks for the tmpfs deployment and its recorded result."""
import importlib.util
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('agentx_tmpfs_launcher_tests', HERE / 'launch_tmpfs.py')
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)
ROOT = HERE.parent
RUN = 'agentx-2000-published-cpu-test'


class TmpfsTests(unittest.TestCase):
    def test_recorded_tuning_and_fresh_namespace(self):
        config = json.loads((ROOT / 'configs' / (launch.NAME + '.json')).read_text())
        plan = launch.plan(ROOT, 8123, RUN)
        self.assertEqual(len(config['argv']), len(plan['argv']))
        allowed = {'--host', '--port', '--profiler-config', '--kv-transfer-config'}
        for index, (old, new) in enumerate(zip(config['argv'], plan['argv'])):
            if old != new:
                self.assertIn(config['argv'][index - 1], allowed)
        env_changes = {'CUDA_VISIBLE_DEVICES', 'PYTHONNOUSERSITE', 'PATH', 'LD_LIBRARY_PATH', 'CPATH',
                       'LANG', 'TZ', 'TASK4_LAUNCH_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_ROOT',
                       'TASK4_WORKLOAD_GENERATION', 'TASK4_WORKLOAD_SNAPSHOT_DIR', 'TMPDIR',
                       'XDG_CACHE_HOME', 'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH',
                       'VLLM_CACHE_ROOT', 'FLASHINFER_WORKSPACE_BASE', 'TASK3_FLASHINFER_WORKSPACE_BASE'}
        for key in config['environment'].keys() | plan['environment'].keys():
            if config['environment'].get(key) != plan['environment'].get(key):
                self.assertIn(key, env_changes)
        def transfer(argv):
            return json.loads(argv[argv.index('--kv-transfer-config') + 1])
        before, after = transfer(config['argv']), transfer(plan['argv'])
        tier = after['kv_connector_extra_config']['secondary_tiers'][0]
        source = before['kv_connector_extra_config']['secondary_tiers'][0]
        self.assertEqual(tier['root_dir'], plan['tmpfs_root'])
        self.assertEqual(tier['root_dir'], tier['backpressure']['root_dir'])
        self.assertEqual(tier['backpressure']['run_id'], RUN)
        for target in [tier, tier['backpressure']]:
            target['root_dir'] = source['root_dir']
        tier['backpressure']['run_id'] = source['backpressure']['run_id']
        self.assertEqual(after, before)
        self.assertEqual(plan['required_host_available_bytes'], 1056 * launch.GIB)
        self.assertEqual(plan['tmpfs_mount_bytes'], 384 * launch.GIB)
        self.assertEqual(plan['tmpfs_file_cap_bytes'], 364 * launch.GIB)
        self.assertFalse(Path(plan['run_directory']).exists())
        self.assertFalse(plan['gpu_probed'])

    def test_invalid_run_and_port(self):
        for name in ['foreign', '../agentx-2000-bad', 'agentx-2000-x/y']:
            with self.assertRaises(ValueError):
                launch.plan(ROOT, 8123, name)
        for port in [80, 65536]:
            with self.assertRaises(ValueError):
                launch.plan(ROOT, port, RUN)

    def test_execution_requires_container(self):
        with self.assertRaises(RuntimeError):
            launch.execute(ROOT, launch.plan(ROOT, 8123, RUN))

    def test_recorded_result(self):
        result = launch.audit.verify(ROOT)
        self.assertEqual(result['formal_requests'], 2329)
        self.assertEqual(result['successful_requests'], 2329)
        self.assertEqual(result['nonmeasured_requests'], 719)
        self.assertEqual(result['window_tokens'], 1959320)
        self.assertAlmostEqual(result['window_tok_s'], 1632.7666666666667)
        self.assertNotIn('torch', sys.modules)
        self.assertNotIn('vllm', sys.modules)


if __name__ == '__main__':
    unittest.main()

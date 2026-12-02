#!/usr/bin/env python3
"""CPU-only tests for the public best-candidate launcher; no GPU/model calls."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('prose_serve_best', Path(__file__).with_name('serve_best.py'))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)
SOURCE_ROOT = Path(os.environ.get('PROSE_TEST_ROOT', str(Path(__file__).resolve().parents[1]))).resolve()


class BestEntryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='prose-best-test-')
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / 'project'
        self.root.mkdir()
        for relative in launcher.SOURCE_SHA:
            target = self.root / launcher.ARCHIVE / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((SOURCE_ROOT / launcher.ARCHIVE / relative).read_bytes())
        self.env = {'PROSE_PYTHON': str(self.base / 'venv/bin/python'),
                    'MODEL_DIR': str(self.base / 'DeepSeek-V4-Flash-0731'),
                    'GPU_IDS': '4,5,6,7', 'PROSE_RUN_DIR': str(self.base / 'run'),
                    'HOME': str(self.base), 'PATH': '/untrusted/path',
                    'MODEL_API_KEY': 'test-secret-never-publish',
                    'BENCH_API_TOKEN': 'test-bench-secret-never-publish',
                    'PYTHONPATH': '/untrusted', 'VLLM_API_KEY': 'inherited-secret',
                    'NCCL_MIN_NCHANNELS': '99'}

    def plan(self):
        return launcher.build_plan(self.root, self.env, now=0)

    def test_exact_best_configuration_and_minimal_environment(self):
        plan, sources = self.plan()
        cmd, env = plan['command'], plan['environment']
        for flag, value in {'--tensor-parallel-size': '4', '--max-num-batched-tokens': '8192',
                            '--prefix-cache-retention-interval': '4096',
                            '--scheduler-cls': 'prose_tuning_scheduler.TunableDecodeFirstScheduler',
                            '--all2all-backend': 'allgather_reducescatter'}.items():
            self.assertEqual(cmd[cmd.index(flag) + 1], value)
        for flag in ['--enable-expert-parallel', '--enable-batch-sharded-sampling',
                     '--enable-force-include-usage', '--enable-prompt-tokens-details']:
            self.assertIn(flag, cmd)
        self.assertEqual(json.loads(cmd[cmd.index('--speculative-config')+1]),
                         {'method':'dspark','num_speculative_tokens':2})
        self.assertEqual(json.loads(cmd[cmd.index('--compilation-config')+1]),
                         {'mode':0,'cudagraph_mode':'FULL_AND_PIECEWISE',
                          'max_prefill_cudagraph_capture_tokens':8192})
        self.assertFalse(json.loads(cmd[cmd.index('--profiler-config')+1])['capture_torch_profiler'])
        self.assertEqual(plan['control'], launcher.CONTROL)
        self.assertEqual(env['NCCL_PROTO'], 'AllReduce:Simple')
        self.assertEqual(env['NCCL_MIN_NCHANNELS'], '16')
        self.assertEqual(env['NCCL_MAX_NCHANNELS'], '16')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '4,5,6,7')
        self.assertNotIn('VLLM_API_KEY', env)
        self.assertNotIn('MODEL_API_KEY', env)
        self.assertNotIn('BENCH_API_TOKEN', env)
        self.assertNotIn('/untrusted', json.dumps(plan))
        self.assertEqual(len(plan['native_source_pins']), 16)
        self.assertEqual(len(sources), 17)
        self.assertFalse(Path(plan['run']).exists())

    def test_dryrun_does_not_execute_missing_python_read_keys_or_probe(self):
        output = io.StringIO()
        with mock.patch.dict(os.environ, self.env, clear=True), contextlib.redirect_stdout(output), \
             mock.patch.object(subprocess, 'check_output', side_effect=AssertionError('no subprocess')), \
             mock.patch.object(socket, 'socket', side_effect=AssertionError('no socket')), \
             mock.patch.object(os, 'execve', side_effect=AssertionError('no exec')):
            self.assertEqual(launcher.main(['--root', str(self.root)]), 0)
        for key in ['test-secret-never-publish','test-bench-secret-never-publish','inherited-secret']:
            self.assertNotIn(key, output.getvalue())
        self.assertFalse((self.base/'run').exists())

    def test_gpu_validation(self):
        for value in ['', '0,0,1,2', '-1,0,1,2', '0,1,2', '0,1,2,3,4',
                      '0,1,2,GPU-foo', '00,1,2,3', '0, 1,2,3']:
            with self.subTest(value=value):
                env = {**self.env, 'GPU_IDS': value}
                with self.assertRaises(ValueError):
                    launcher.build_plan(self.root, env)
        for value in ['0,1,2,3', '4,5,6,7', '11,13,15,17']:
            self.assertEqual(launcher.build_plan(self.root, {**self.env,'GPU_IDS':value})[0]['environment']['CUDA_VISIBLE_DEVICES'],value)

    def test_port_paths_and_existing_runs(self):
        for value in ['0','1023','65536','-1','18007;echo secret','1e4','']:
            with self.subTest(value=value), self.assertRaises(ValueError):
                launcher.build_plan(self.root, {**self.env, 'PORT':value})
        for key in ['PROSE_PYTHON','MODEL_DIR','PROSE_RUN_DIR']:
            with self.subTest(key=key), self.assertRaises(ValueError):
                launcher.build_plan(self.root, {**self.env,key:'relative/path'})
        with self.assertRaises(ValueError):
            launcher.build_plan(self.root,{**self.env,'PROSE_PYTHON':'/home/zoujiarui/aiinfra/task7/runtime/venv/bin/python'})
        (self.base/'run').mkdir()
        with self.assertRaises(ValueError):self.plan()
        for run in [str(self.root),str(self.root/'archive/fresh'),str(self.root/'tools/fresh')]:
            with self.subTest(run=run),self.assertRaises(ValueError):
                launcher.build_plan(self.root,{**self.env,'PROSE_RUN_DIR':run})

    def test_changed_source_pin_and_source_symlink_rejected(self):
        source = self.root/launcher.ARCHIVE/'tp4-ep/tp4_ep_adapter.py'
        original = source.read_bytes()
        source.write_bytes(original+b'\n# changed\n')
        with self.assertRaisesRegex(ValueError,'SHA256'):self.plan()
        source.unlink()
        external=self.base/'external.py';external.write_bytes(original)
        source.symlink_to(external)
        with self.assertRaisesRegex(ValueError,'Symlink'):self.plan()

    def test_safe_runtime_relocation_preserves_other_bytes(self):
        plan,sources=self.plan()
        original=sources['tp4-ep/tp4_ep_bootstrap.py']
        purelib=self.base/'venv/lib/python3.12/site-packages'
        relocated=launcher.adapt_bootstrap(original,purelib)
        old=('RUNTIME = Path("'+launcher.HISTORICAL_SITE+'")').encode()
        new=('RUNTIME = Path('+repr(str(purelib))+')').encode()
        self.assertEqual(relocated.replace(new,old,1),original)
        self.assertEqual(original.count(old),1)
        self.assertNotEqual(launcher.digest(relocated),launcher.digest(original))
        with self.assertRaises(ValueError):launcher.adapt_bootstrap(original.replace(old,b'RUNTIME=unknown'),purelib)
        with self.assertRaises(ValueError):launcher.adapt_bootstrap(original+old,purelib)
        compile(relocated,'relocated_bootstrap.py','exec')

    def test_all_native_pins_enforced(self):
        purelib=self.base/'site-packages';purelib.mkdir()
        pins={}
        for i in range(13):
            relative=f'package/source{i}.py'
            path=purelib/relative;path.parent.mkdir(exist_ok=True);path.write_text(f'value={i}\n')
            pins[relative]=launcher.digest(path.read_bytes())
        launcher.verify_native(purelib,pins)
        (purelib/'package/source12.py').write_text('changed\n')
        with self.assertRaisesRegex(ValueError,'Native source'):launcher.verify_native(purelib,pins)
        (purelib/'package/source12.py').unlink()
        external=self.base/'native.py';external.write_text('value=12\n')
        (purelib/'package/source12.py').symlink_to(external)
        with self.assertRaisesRegex(ValueError,'Symlink'):launcher.verify_native(purelib,pins)

    def test_selected_gpu_busy_refused_with_stubbed_tools(self):
        calls=[]
        def fake(args,**kwargs):
            calls.append(args)
            return '0\n0\n64\n0\n'
        with mock.patch.object(subprocess,'check_output',side_effect=fake):
            with self.assertRaisesRegex(ValueError,'occupied'):launcher.check_gpus('4,5,6,7',{})
        self.assertEqual(len(calls),1)
        self.assertEqual(calls[0][1:3],['-i','4,5,6,7'])
        with mock.patch.object(subprocess,'check_output',side_effect=['0\n0\n0\n0\n','12345\n']):
            with self.assertRaisesRegex(ValueError,'compute processes'):launcher.check_gpus('4,5,6,7',{})

    def test_occupied_port_refused_without_stopping_anything(self):
        manager = mock.MagicMock()
        manager.__enter__.return_value.bind.side_effect = OSError('in use')
        with mock.patch.object(socket, 'socket', return_value=manager):
            with self.assertRaisesRegex(ValueError, 'Port occupied'):
                launcher.check_port(18007)
        manager.__enter__.return_value.bind.assert_called_once_with(('127.0.0.1', 18007))

    def test_execute_receipt_has_no_secret_and_exec_gets_key(self):
        plan,sources=self.plan()
        purelib=self.base/'venv/lib/python3.12/site-packages';purelib.mkdir(parents=True)
        calls=[]
        def fake_output(args,**kwargs):
            calls.append((args,kwargs))
            if 'prepare_runtime.py' in args[2]:return 'runtime source checks passed\n'
            if '-c' in args:return json.dumps({'purelib':str(purelib)})
            raise AssertionError('unexpected subprocess '+repr(args))
        class ExecReached(Exception):pass
        captured={}
        def fake_exec(executable,args,env):
            captured.update(executable=executable,args=args,env=env)
            raise ExecReached()
        with mock.patch.object(subprocess,'check_output',side_effect=fake_output), \
             mock.patch.object(launcher,'verify_native') as verify, \
             mock.patch.object(launcher,'check_gpus') as gpu, \
             mock.patch.object(launcher,'check_port') as port, \
             mock.patch.object(os,'execve',side_effect=fake_exec), \
             mock.patch.object(os,'chdir'):
            with self.assertRaises(ExecReached):launcher.execute(plan,sources,self.env)
        verify.assert_called_once_with(purelib,plan['native_source_pins'])
        gpu.assert_called_once()
        port.assert_called_once_with(18007)
        self.assertIn('-I',calls[1][0]);self.assertIn('-S',calls[1][0])
        run=Path(plan['run'])
        receipt=(run/'launch.json').read_text()
        for secret in ['test-secret-never-publish','test-bench-secret-never-publish','inherited-secret']:
            self.assertNotIn(secret,receipt)
        self.assertEqual(captured['env']['VLLM_API_KEY'],'test-secret-never-publish')
        self.assertEqual(json.loads((run/'control.json').read_text()),launcher.CONTROL)
        transformed=json.loads(receipt)['overlay_transformations']
        self.assertEqual(sum(row['runtime_path_only_relocated'] for row in transformed),2)
        self.assertEqual((run/'overlay/tuning/tuning_control.py').read_bytes(),sources['tuning/tuning_control.py'])
        self.assertEqual(captured['env']['PROSE_FP8_TP_SUM'], '1')
        self.assertEqual((run/'overlay/int8-g8/int8_transport.py').read_bytes(), sources['int8-g8/int8_transport.py'])
        original = sources['int8-g8/fp8_bootstrap.py']
        relocated = (run/'overlay/int8-g8/fp8_bootstrap.py').read_bytes()
        before = ('RUNTIME = Path(' + repr(launcher.HISTORICAL_SITE + '/vllm') + ')').encode()
        after = ('RUNTIME = Path(' + repr(str(purelib / 'vllm')) + ')').encode()
        self.assertEqual(relocated.replace(after, before, 1), original)

        for args,kwargs in calls:
            self.assertNotIn('VLLM_API_KEY',kwargs['env'])
            self.assertNotIn('PYTHONPATH',kwargs['env'])


if __name__=='__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""CPU regressions: fake benchmark transport and fake GPU/service executables."""
import contextlib
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(TOOLS))
import audit_result
import bench_remote


def fixture():
    result = {'valid': True, 'benchmark': {'profile': 'prose-v1',
              'profile_sha256': audit_result.PROFILE_SHA, 'runner_sha256': audit_result.RUNNER_SHA,
              'assets_sha256': {'prose/suite.jsonl': audit_result.ASSET_SHA}},
              'request': {'profile': 'prose-v1', 'model': 'deepseek-v4-flash', 'mode': 'concurrency',
                          'gpus': 4, 'warmup_s': 30, 'duration_s': 120, 'drain_s': 120,
                          'cooldown_s': 10, 'temperature': 0, 'thinking': False, 'output_mode': 'exact', 'seed': 42, 'concurrency': [64]},
              'points': [{'load': 'concurrency=64', 'requests_sent': 1, 'requests_ok': 1,
                          'requests_err': 0, 'agg': {'output_tps': 512.0, 'output_tps_window': None}}]}
    row = {'measured': True, 'point': 'concurrency=64', 'point_index': 0,
           'http_status': 200, 'finish': 'length', 'overflow': False,
           'input_usage_known': True, 'output_usage_known': True, 'in_tokens': 804,
           'out_tokens': 1024, 'target_osl': 1024, 'start': 0.0, 'e2e': 2.0,
           'window_out_tokens': None, 'cache_usage_known': False, 'cached_tokens': 0}
    return result, [row]


class AuditTests(unittest.TestCase):
    def test_valid_unknown_accounting_stays_unknown(self):
        result, rows = fixture()
        report = audit_result.audit(result, rows, ['concurrency=64'])
        self.assertTrue(report['accepted'])
        self.assertIsNone(report['points'][0]['output_tps_window'])
        self.assertFalse(report['points'][0]['cache_usage_known'])
        self.assertFalse(report['points'][0]['zero_cache_established'])

    def test_stream_usage_exact_output_and_invalid_rejected(self):
        changes = [{'err': 'SSE stream incomplete'}, {'error': 'stream failed'},
                   {'error_kind': 'SSEProtocolError'}, {'finish': 'error'}, {'finish': 'stop'},
                   {'overflow': True}, {'input_usage_known': False}, {'output_usage_known': False},
                   {'out_tokens': 1023}, {'in_tokens': None}, {'start': float('nan')},
                   {'cache_usage_known': True, 'cached_tokens': 805}, {'window_out_tokens': -1}]
        for change in changes:
            with self.subTest(change=change):
                result, rows = fixture(); rows[0].update(change)
                self.assertFalse(audit_result.audit(result, rows)['accepted'])
        result, rows = fixture(); result['valid'] = False
        self.assertFalse(audit_result.audit(result, rows)['accepted'])

    def test_nonmeasured_failures_and_summary_mismatch_rejected(self):
        result, rows = fixture(); bad = dict(rows[0], measured=False, err='warmup failed')
        self.assertFalse(audit_result.audit(result, rows + [bad])['accepted'])
        result['points'][0]['requests_sent'] = 2
        self.assertFalse(audit_result.audit(result, rows)['accepted'])

    def test_optimized_python_still_validates(self):
        with tempfile.TemporaryDirectory() as temporary:
            out = Path(temporary); result, rows = fixture(); result['valid'] = False
            (out/'result.json').write_text(json.dumps(result))
            (out/'requests.jsonl').write_text(json.dumps(rows[0])+'\n')
            proc = subprocess.run([sys.executable, '-I', '-S', '-B', '-O', str(TOOLS/'audit_result.py'), str(out)], text=True, capture_output=True)
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(json.loads(proc.stdout)['accepted'])

    def test_published_762_archive(self):
        path = TOOLS.parent/'archive/task7/results/dspark-k2-b12x-batch-sharded/c64-seed42/prose-v1'
        if not path.is_dir():
            self.skipTest('Published archive not present beside this temporary source copy')
        report = audit_result.audit_directory(path)
        self.assertTrue(report['accepted'], report['validation_errors'])
        point = report['points'][0]
        self.assertEqual((point['formal'], point['success'], point['nonmeasured']), (323,323,64))
        self.assertAlmostEqual(point['output_tps'], 762.3425404310871)
        self.assertIsNone(point['output_tps_window'])
        self.assertFalse(point['cache_usage_known'])


class ClientTests(unittest.TestCase):
    def run_client(self, status='completed', valid=True, bad_row=False, post_timeout=False):
        result, rows = fixture(); result['valid'] = valid
        if bad_row: rows[0]['err'] = 'incomplete stream'
        calls = []
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        out = Path(temporary.name)/'new'
        def transport(url, token, body=None):
            calls.append((url, body))
            if url.endswith('/v1/profiles'):
                return json.dumps({'profiles':[{'id':'prose-v1','sha256':bench_remote.PROFILE_SHA}]}).encode()
            if body is not None:
                self.assertTrue((out/'submission-intent.json').is_file())
                if post_timeout: raise TimeoutError('ambiguous fixture POST timeout')
                return b'{"id":"cpu-job"}'
            if '?wait_s=' in url: return json.dumps({'status':status}).encode()
            name = url.rsplit('/',1)[-1]
            if name == 'result.json': return json.dumps(result).encode()
            if name == 'requests.jsonl': return (json.dumps(rows[0])+'\n').encode()
            return b'fixture-credential-value'
        env = {'BENCH_URL':'https://fixture.invalid','BENCH_API_TOKEN':'fixture-credential-value','MODEL_API_KEY':'fixture-model-key'}
        captured = io.StringIO(); error = None
        with patch.dict(os.environ, env), patch.object(bench_remote,'request',side_effect=transport), contextlib.redirect_stdout(captured):
            try: bench_remote.main(['--model-url','https://model.invalid/v1','--out',str(out),'--execute'])
            except (RuntimeError, TimeoutError) as exc: error = exc
        self.assertEqual(sum(body is not None for _,body in calls), 1)
        self.assertTrue((out/'submission-intent.json').is_file())
        if not post_timeout:
            self.assertTrue(all((out/name).is_file() for name in bench_remote.ARTIFACTS))
            self.assertTrue((out/'audit.json').is_file())
            self.assertNotIn('fixture-credential-value', (out/'runner.log').read_text())
        return error, out, captured.getvalue()

    def test_completed_valid_accepts(self):
        error, _, output = self.run_client()
        self.assertIsNone(error); self.assertTrue(json.loads(output)['accepted'])

    def test_failed_cancelled_invalid_and_bad_rows_preserve_artifacts(self):
        for status, valid, bad in [('failed',True,False),('cancelled',True,False),('completed',False,False),('completed',True,True)]:
            with self.subTest(status=status,valid=valid,bad=bad):
                error, _, output = self.run_client(status,valid,bad)
                self.assertIsInstance(error, RuntimeError)
                self.assertFalse(json.loads(output)['accepted'])

    def test_ambiguous_post_never_retries(self):
        error, _, _ = self.run_client(post_timeout=True)
        self.assertIsInstance(error, TimeoutError)

    def test_dry_run_reads_no_credentials_or_network(self):
        with patch.object(bench_remote,'request',side_effect=AssertionError('network called')), patch.dict(os.environ,{},clear=True), contextlib.redirect_stdout(io.StringIO()):
            bench_remote.main(['--model-url','http://127.0.0.1:18007/v1'])


class LaunchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(); self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name); (self.root/'tools').mkdir(); (self.root/'bin').mkdir()
        shutil.copy(TOOLS/'serve.sh', self.root/'tools/serve.sh')
        fake = self.root/'bin/python'
        fake.write_text('#!'+sys.executable+'\nimport sys,os,json,subprocess\nfrom pathlib import Path\n'
            'root=Path('+repr(str(self.root))+')\n'
            'if len(sys.argv)>1 and sys.argv[1].endswith("/vllm"):\n'
            ' (root/"exec.json").write_text(json.dumps({"environment":dict(os.environ),"argv":sys.argv[1:]}))\n'
            'elif sys.argv[1:4]==["-I","-S","-"]:\n'
            ' raise SystemExit(subprocess.run([sys.executable,*sys.argv[1:]],input=sys.stdin.buffer.read()).returncode)\n'
            'else: print("fixture runtime check")\n')
        fake.chmod(0o755)
        smi = self.root/'bin/nvidia-smi'
        smi.write_text('#!'+sys.executable+'\nimport sys\nfrom pathlib import Path\n'
            'root=Path('+repr(str(self.root))+')\n'
            'with (root/"smi-calls.txt").open("a") as out:out.write(repr(sys.argv[1:])+"\\n")\n'
            'if "--query-gpu=memory.used" in sys.argv:print("0\\n0\\n0\\n0")\n')
        smi.chmod(0o755)
        self.env = {**os.environ,'PATH':str(self.root/'bin')+os.pathsep+os.environ.get('PATH','/usr/bin:/bin'),
                    'PROSE_PYTHON':str(fake),'MODEL_DIR':str(self.root/'model'),'GPU_IDS':'0,1,2,3',
                    'PROSE_RUN_DIR':str(self.root/'run'),'MODEL_API_KEY':'fixture-model-private',
                    'B12X_MHC_PDL':'1','B12X_AUTOTUNE':'0','B12X_COMPILE_CACHE_DIR':'/old/shared',
                    'TASK4_BAD':'1','VLLM_BAD':'1','NCCL_BAD':'1','TORCH_LOGS':'bad-setting',
                    'TRITON_CACHE_DIR':'/old/triton','PYTHONPATH':'/old/hook','PYTHONHOME':'/bad/python',
                    'PYTHONSTARTUP':'/old/startup','PYTORCH_CUDA_ALLOC_CONF':'bad-setting'}

    def call(self,*args):
        return subprocess.run(['bash',str(self.root/'tools/serve.sh'),*args],env=self.env,text=True,capture_output=True)

    def test_dry_run_no_execution(self):
        proc = self.call('--dry-run')
        self.assertEqual(proc.returncode,0,proc.stderr)
        self.assertFalse((self.root/'smi-calls.txt').exists())
        self.assertFalse((self.root/'run').exists())
        self.assertNotIn('fixture-model-private',proc.stdout)

    def test_execute_isolates_environment_cache_and_receipt(self):
        proc = self.call('--execute'); self.assertEqual(proc.returncode,0,proc.stderr)
        actual = json.loads((self.root/'exec.json').read_text())
        env = actual['environment']
        for key in ('B12X_MHC_PDL','B12X_AUTOTUNE','TASK4_BAD','VLLM_BAD','NCCL_BAD','TORCH_LOGS','PYTHONPATH','PYTHONHOME','PYTHONSTARTUP','PYTORCH_CUDA_ALLOC_CONF'):
            self.assertNotIn(key,env)
        for key in ('B12X_COMPILE_CACHE_DIR','TRITON_CACHE_DIR','CUDA_CACHE_PATH','FLASHINFER_WORKSPACE_BASE','VLLM_CACHE_ROOT','TORCH_EXTENSIONS_DIR','TMPDIR'):
            self.assertTrue(Path(env[key]).is_relative_to(self.root/'run'))
            self.assertTrue(Path(env[key]).is_dir())
        self.assertEqual(env['VLLM_API_KEY'],'fixture-model-private')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0,1,2,3')
        receipt = (self.root/'run/launch.json').read_text()
        self.assertNotIn('fixture-model-private',receipt)
        self.assertNotIn('VLLM_API_KEY',json.loads(receipt)['environment'])
        calls = (self.root/'smi-calls.txt').read_text().splitlines()
        self.assertEqual(len(calls),2)
        self.assertTrue(all("'0,1,2,3'" in call for call in calls))

    def test_rejects_existing_run_and_out_of_scope_gpu(self):
        self.env['GPU_IDS']='0,1,2,4'
        self.assertNotEqual(self.call('--execute').returncode,0)
        self.env['GPU_IDS']='0,1,2,3'; (self.root/'run').mkdir()
        self.assertNotEqual(self.call('--execute').returncode,0)
        self.assertFalse((self.root/'smi-calls.txt').exists())


if __name__ == '__main__':
    unittest.main(verbosity=2)

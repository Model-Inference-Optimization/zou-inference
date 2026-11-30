"""Saved-ledger and mocked-client regressions; no service or GPU access."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load('audit_result')
client = load('bench_remote')
ARCHIVE = HERE.parent / 'source/work/results/cohort30s-001'


class AuditTests(unittest.TestCase):
    def setUp(self):
        directory = ARCHIVE / 'synthetic-c64-01'
        self.result = json.loads((directory / 'result.json').read_text())
        self.rows = [json.loads(x) for x in (directory / 'requests.jsonl').read_text().splitlines()]

    def test_both_published_rounds(self):
        for n, expected in [(1, 2364.9083333333333), (2, 2357.5416666666665)]:
            self.assertAlmostEqual(audit.audit(ARCHIVE / f'synthetic-c64-0{n}')['output_tps_window'], expected)

    def test_invalid_result(self):
        self.result['valid'] = False
        with self.assertRaises(ValueError):
            audit.audit_data(self.result, self.rows)

    def test_http200_stream_error_and_nonmeasured_failure(self):
        for measured in (True, False):
            rows = copy.deepcopy(self.rows)
            next(r for r in rows if r['measured'] is measured)['error_kind'] = 'stream_error'
            with self.assertRaises(ValueError):
                audit.audit_data(self.result, rows)

    def test_unknown_usage_and_cached_tokens(self):
        for key, value in [('cache_usage_known', False), ('cached_tokens', 256), ('finish', 'stop')]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                audit.audit_data(self.result, rows)

    def test_missing_cutoff_or_wrong_arithmetic(self):
        rows = copy.deepcopy(self.rows)
        next(r for r in rows if r['measured'])['window_out_tokens'] = None
        with self.assertRaises(ValueError):
            audit.audit_data(self.result, rows)
        self.result['points'][0]['agg']['output_tps_window'] += 1
        with self.assertRaises(ValueError):
            audit.audit_data(self.result, self.rows)

    def test_changed_contract(self):
        self.result['benchmark']['parameters']['drain_s'] = 30
        with self.assertRaises(ValueError):
            audit.audit_data(self.result, self.rows)

    def test_client_rejects_failed_invalid_and_missing_artifacts(self):
        for state, invalid, missing in [('failed', False, False), ('completed', True, False),
                                        ('completed', False, True), ('completed', False, False)]:
            with self.subTest(state=state, invalid=invalid, missing=missing), tempfile.TemporaryDirectory() as temp:
                out = Path(temp) / 'new'
                endpoint = 'http://127.0.0.1:18011/v1'
                job_id = 'a' * 32
                fixture = ARCHIVE / 'synthetic-c64-01'
                posts = []

                def request(url, token, body=None):
                    if body is not None:
                        posts.append(body)
                        return json.dumps({'id': job_id}).encode()
                    if url.endswith('/v1/profiles'):
                        return json.dumps({'profiles': [{'id': client.PROFILE, 'sha256': client.PROFILE_SHA}]}).encode()
                    if '/v1/jobs?limit=' in url:
                        return b'{"jobs":[]}'
                    if '?wait_s=' in url:
                        return json.dumps({'id': job_id, 'status': state,
                                           'spec': {'url': endpoint, 'profile': client.PROFILE}}).encode()
                    name = url.rsplit('/', 1)[-1]
                    if name == 'result.json' and invalid:
                        result = copy.deepcopy(self.result)
                        result['valid'] = False
                        return json.dumps(result).encode()
                    if name == 'chart.png' and missing:
                        raise client.HTTPError(url, 404, 'missing fixture', {}, None)
                    return (fixture / name).read_bytes()

                with patch.dict(client.os.environ, {'BENCH_URL': 'http://127.0.0.1:18920',
                                                     'BENCH_API_TOKEN': 'fixture-token'}, clear=True), \
                     patch.object(sys, 'argv', ['bench_remote.py', '--model-url', endpoint,
                                                 '--out', str(out), '--execute']), \
                     patch.object(client, 'request', side_effect=request), \
                     patch('builtins.print'):
                    if state != 'completed' or invalid or missing:
                        with self.assertRaises(ValueError):
                            client.main()
                    else:
                        client.main()
                        self.assertTrue((out / 'accounting-verified.json').is_file())
                self.assertEqual(len(posts), 1)
                self.assertTrue((out / 'result.json').is_file())
                self.assertTrue((out / 'artifact-manifest.json').is_file())


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Read-only SHA/token/timing audit. Standard library only; never probes GPUs."""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import struct

RUN = '20261115T150822Z-f37ad671'
SERVICE = '20261115T150500Z-tp1-dp4-ep1-b12x-offload96-mbt8576-blk256-logits512m-adapt0'
CORPUS = 'data/swebench-v1/independent-c128-isl131072.jsonl'
CORPUS_SHA = '060bbc509f7a2a6c4a0f8d1b5b2816fcddb9e52f56187315c618a860705c89cf'


def read(path):
    return json.loads(path.read_text())


def inside(root, relative):
    p = PurePosixPath(relative)
    if not relative or p.is_absolute() or '..' in p.parts:
        raise ValueError('Unsafe archive path: ' + relative)
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Archive path escapes root: ' + relative)
    return path


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_archive(root, *, token_corpus=True):
    root = Path(root).resolve()
    records = read(root / 'SOURCE-MANIFEST.json')
    require(isinstance(records, list) and records, 'SOURCE-MANIFEST must be a nonempty list')
    paths = set()
    for row in records:
        path = inside(root, row['path'])
        require(row['path'] not in paths, 'Duplicate source manifest path')
        paths.add(row['path'])
        require(path.is_file(), 'Missing archive file: ' + row['path'])
        require(path.stat().st_size == row['bytes'], 'Archive size mismatch: ' + row['path'])
        require(digest(path) == row['sha256'], 'Archive SHA mismatch: ' + row['path'])
    run = root / 'results' / RUN
    recovery = read(run / 'recover-config.json')['source_sha256']
    require(len(recovery) == 81, 'Expected all 81 original recovery source hashes')
    for rel, sha in recovery.items():
        require(digest(inside(root, rel)) == sha, 'Recovery source mismatch: ' + rel)
    config = read(run / 'run-config.json')
    summary = read(run / 'summary.json')
    formal = read(run / 'formal-records.json')
    manifest = read(run / 'workload-manifest.json')
    require(len(formal) == 256 and summary['planned_requests'] == summary['recorded_requests'] == 256,
            'Formal request count differs')
    pairs = {(r['history_id'], r['request_ordinal']) for r in formal}
    require(pairs == {(i, j) for i in range(128) for j in range(2)} and len(pairs) == len(formal),
            'Formal history/request identity differs')
    require(all(r['http_status'] == 200 and r.get('error') is None and
                r['prompt_tokens'] == 131072 and r['cached_tokens'] == 126976 and
                r['completion_tokens'] == 1024 for r in formal), 'Formal usage/cache/success mismatch')
    expected = {(h['history_id'], j): sha for h in manifest['histories']
                for j, sha in enumerate(h['formal_prompt_sha256'])}
    require(all(r['prompt_sha256'] == expected[(r['history_id'], r['request_ordinal'])]
                for r in formal), 'Formal prompt hash mismatch')
    wall = summary['formal_wall_seconds']
    require(math.isfinite(wall) and wall > 0 and
            all(0 <= r['started_offset_s'] <= r['first_token_offset_s'] <= r['finished_offset_s'] <= wall
                for r in formal), 'Formal timing boundary mismatch')
    active = peak = 0
    for _, delta in sorted((time, change) for r in formal for time, change in
                           [(r['started_offset_s'], 1), (r['finished_offset_s'], -1)]):
        active += delta
        peak = max(active, peak)
    output = sum(r['completion_tokens'] for r in formal)
    require(peak == 128 and active == 0, 'C128 peak/drain mismatch')
    require(output == summary['successful_completion_tokens'] == 262144 and
            summary['successful_requests'] == 256 and summary['valid_primary_result'] is True,
            'Formal output sum/validity mismatch')
    require(math.isclose(output / wall, summary['aggregate_output_tokens_per_second'], rel_tol=1e-12),
            'Formal throughput formula mismatch')
    require(read(run / 'fixed-contract-audit.json')['all_passed'] is True, 'Original audit not passed')
    for name, sha in config['measurement_source_sha256'].items():
        require(digest(inside(run / 'measurement-source', name)) == sha,
                'Original measurement source mismatch: ' + name)
    corpus = root / CORPUS
    require(config['corpus_sha256'] == CORPUS_SHA and digest(corpus) == CORPUS_SHA,
            'Fixed corpus SHA mismatch')
    histories = 0
    if token_corpus:
        first_blocks = set()
        with corpus.open() as stream:
            for i, line in enumerate(stream):
                row = json.loads(line)
                ids = row['prompt_token_ids']
                require(row['history_id'] == i and len(ids) == row['prompt_tokens'] == 131072,
                        'Corpus token count/order mismatch')
                require(all(type(token) is int and 0 <= token < 2**32 for token in ids),
                        'Invalid corpus token ID')
                raw = struct.pack('<' + 'I' * len(ids), *ids)
                require(hashlib.sha256(raw).hexdigest() == row['prompt_token_sha256'],
                        'Corpus history hash mismatch')
                first_blocks.add(hashlib.sha256(raw[:256 * 4]).hexdigest())
                histories += 1
        require(histories == 128 and len(first_blocks) == 128, 'Corpus independence/count mismatch')
    return {'passed': True, 'manifest_files': len(records), 'recovery_sources': len(recovery),
            'formal_requests': 256, 'cached_tokens_per_request': 126976,
            'new_tokens_per_request': 4096, 'output_tokens': output, 'peak_concurrency': peak,
            'formal_wall_seconds': wall, 'output_tok_s': output / wall,
            'corpus_sha256': CORPUS_SHA, 'corpus_histories_checked': histories,
            'model_quality_equivalence_established': False, 'gpu_probed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.root), indent=2))


if __name__ == '__main__':
    main()

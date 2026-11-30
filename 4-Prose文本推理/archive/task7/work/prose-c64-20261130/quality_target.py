#!/usr/bin/env python3
"""Serial target-only continuation canary for the task7 model endpoint.

No HTTP is performed without --run-http. Each target-chain request has
max_tokens=1; this is a scheduler property, not a fictitious disable-MTP flag.
Use only after the official benchmark drains. A canary is not a quality suite.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid

TASK = Path('/home/zoujiarui/aiinfra/task7')
RUNTIME = TASK / 'runtime/vllm-0.34.0-managed/lib/python3.12/site-packages/vllm'
SOURCE_FILES = (
    'entrypoints/openai/chat_completion/protocol.py',
    'entrypoints/openai/chat_completion/serving.py',
    'entrypoints/openai/completion/protocol.py',
    'entrypoints/openai/completion/serving.py',
    'v1/core/sched/scheduler.py',
)


def write_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def int_ids(value, name):
    if not isinstance(value, list) or any(type(x) is not int or x < 0 for x in value):
        raise ValueError(name + ' must be a list of nonnegative integer token IDs')
    return list(value)


def default_cases():
    return [
        {'label': 'multiply', 'prompt': 'What is 17 multiplied by 23? Give only the integer.', 'expected': '391'},
        {'label': 'square', 'prompt': 'What is 12 multiplied by 12? Give only the integer.', 'expected': '144'},
        {'label': 'subtract', 'prompt': 'What is 1000 minus 237? Give only the integer.', 'expected': '763'},
        {'label': 'copy', 'prompt': 'Return only this exact marker: Q7M-314159-Z', 'expected': 'Q7M-314159-Z'},
    ]


def load_cases(path):
    if path is None:
        return default_cases()
    cases = json.loads(Path(path).read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError('Cases must be a nonempty JSON list')
    labels = set()
    for case in cases:
        label = case.get('label')
        if not isinstance(label, str) or not label or label in labels:
            raise ValueError('Each case needs a unique nonempty label')
        labels.add(label)
        if ('prompt' in case) == ('prompt_token_ids' in case):
            raise ValueError('Each case must contain exactly one of prompt or prompt_token_ids')
        if 'prompt_token_ids' in case:
            ids = int_ids(case['prompt_token_ids'], 'prompt_token_ids')
            if not ids:
                raise ValueError('Empty token prompt is unsupported')
        elif not isinstance(case['prompt'], str) or not case['prompt']:
            raise ValueError('prompt must be nonempty text')
    return cases


def source_evidence():
    hashes = {str(RUNTIME / name): hashlib.sha256((RUNTIME / name).read_bytes()).hexdigest()
              for name in SOURCE_FILES}
    chat = (RUNTIME / SOURCE_FILES[0]).read_text()
    completion = (RUNTIME / SOURCE_FILES[2]).read_text()
    scheduler = (RUNTIME / SOURCE_FILES[4]).read_text()
    required = {
        'chat_token_ids': 'return_token_ids:' in chat and 'prompt_token_ids:' in chat,
        'completion_token_ids': 'return_token_ids:' in completion and 'prompt_token_ids:' in completion,
        'completion_integer_prompt': 'list[Annotated[int, Field(ge=0)]]' in completion,
        'scheduler_last_token_drafts_unused': 'def _drafts_unused(' in scheduler
            and 'This step samples the request\'s last output token' in scheduler,
    }
    if not all(required.values()):
        raise RuntimeError('Pinned API/scheduler contract changed: ' + repr(required))
    return {'sha256': hashes, 'contract_checks': required}


def request_body(case, model, max_tokens, cache_salt):
    common = {'model': model, 'max_tokens': max_tokens, 'temperature': 0,
              'seed': 0, 'stream': False, 'return_token_ids': True,
              'cache_salt': cache_salt}
    if 'prompt_token_ids' in case:
        common.update(prompt=list(case['prompt_token_ids']), add_special_tokens=False,
                      logprobs=5)
        return '/v1/completions', common
    common.update(messages=[{'role': 'user', 'content': case['prompt']}],
                  chat_template_kwargs={'thinking': False}, logprobs=True, top_logprobs=5)
    return '/v1/chat/completions', common


def extract(route, response, expected_prompt=None):
    choices = response.get('choices')
    if not isinstance(choices, list) or len(choices) != 1:
        raise RuntimeError('Expected exactly one response choice')
    choice = choices[0]
    ids = int_ids(choice.get('token_ids'), 'choice.token_ids')
    prompt = (response.get('prompt_token_ids') if route.endswith('/chat/completions')
              else choice.get('prompt_token_ids'))
    prompt = int_ids(prompt, 'actual prompt_token_ids')
    if expected_prompt is not None and prompt != expected_prompt:
        raise RuntimeError('API retokenized or prepended tokens to the supplied integer prompt')
    text = ((choice.get('message') or {}).get('content') or '') if route.endswith('/chat/completions') else choice.get('text', '')
    logprobs = choice.get('logprobs')
    if not isinstance(logprobs, dict):
        raise RuntimeError('Response did not provide requested logprobs')
    if route.endswith('/chat/completions'):
        chosen_logprobs = [entry.get('logprob') for entry in logprobs.get('content', [])]
        top_entries = [entry.get('top_logprobs', []) for entry in logprobs.get('content', [])]
        alternatives = [[entry.get('logprob') for entry in group] for group in top_entries]
    else:
        chosen_logprobs = logprobs.get('token_logprobs', [])
        alternatives = [list((group or {}).values()) for group in logprobs.get('top_logprobs', [])]
    if any(value is not None and not math.isfinite(value) for value in chosen_logprobs):
        raise RuntimeError('Nonfinite selected-token logprob')
    margins = []
    for group in alternatives:
        finite = sorted((v for v in group if isinstance(v, (int, float)) and math.isfinite(v)), reverse=True)
        margins.append(finite[0] - finite[1] if len(finite) >= 2 else None)
    return {'token_ids': ids, 'prompt_token_ids': prompt, 'text': text,
            'finish_reason': choice.get('finish_reason'), 'stop_reason': choice.get('stop_reason'),
            'selected_logprobs': chosen_logprobs, 'top1_top2_logprob_margin': margins,
            'usage': response.get('usage')}


def divergence(a, b):
    for index, (left, right) in enumerate(zip(a, b)):
        if left != right:
            return index
    return min(len(a), len(b)) if len(a) != len(b) else None


def target_chain(post, case, model, max_tokens, cache_salt):
    route, body = request_body(case, model, 1, cache_salt)
    response = post(route, body)
    first = extract(route, response, case.get('prompt_token_ids'))
    if len(first['token_ids']) > 1:
        raise RuntimeError('max_tokens=1 returned multiple token IDs')
    prompt = first['prompt_token_ids']
    generated = list(first['token_ids'])
    steps = [{'route': route, 'request': body, 'response': response, 'parsed': first}]
    text_parts = [first['text']]
    current = first
    while len(generated) < max_tokens and current['finish_reason'] == 'length' and current['token_ids']:
        supplied = prompt + generated
        body = {'model': model, 'prompt': supplied, 'add_special_tokens': False,
                'max_tokens': 1, 'temperature': 0, 'seed': 0, 'stream': False,
                'return_token_ids': True, 'logprobs': 5, 'cache_salt': cache_salt}
        response = post('/v1/completions', body)
        current = extract('/v1/completions', response, supplied)
        if len(current['token_ids']) > 1:
            raise RuntimeError('max_tokens=1 returned multiple token IDs')
        steps.append({'route': '/v1/completions', 'request': body, 'response': response, 'parsed': current})
        generated.extend(current['token_ids'])
        text_parts.append(current['text'])
    return {'prompt_token_ids': prompt, 'generated_token_ids': generated,
            'text_fragments_joined': ''.join(text_parts), 'steps': steps,
            'finish_reason': current['finish_reason'],
            'warning': 'Text fragments can split UTF-8/subword boundaries; compare token IDs first.'}


class Client:
    def __init__(self, base_url, key, directory, timeout):
        self.base_url, self.key, self.directory, self.timeout = base_url.rstrip('/'), key, directory, timeout
        self.sequence = 0

    def __call__(self, route, body):
        self.sequence += 1
        record = {'sequence': self.sequence, 'route': route, 'request': body, 'started': time.time()}
        path = self.directory / ('http-%04d.json' % self.sequence)
        write_json(path, record)
        req = urllib.request.Request(self.base_url + route, data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.key})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read().decode()
                record.update(status=response.status, raw_response=raw)
                result = json.loads(raw)
            record['response'] = result
            return result
        except urllib.error.HTTPError as error:
            # No headers are persisted; credentials remain local to this process.
            record.update(status=error.code, raw_response=error.read().decode(errors='replace'))
            raise
        except Exception as error:
            record['error'] = type(error).__name__ + ': ' + str(error)
            raise
        finally:
            record['finished'] = time.time()
            write_json(path, record)


def run(args):
    cases = load_cases(args.cases)
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=False)
    manifest = {'kind': 'target-only-continuation-canary', 'started': time.time(),
                'method': 'Each independent request permits exactly one target output token; no disable-MTP field.',
                'benchmark': False, 'max_tokens': args.max_tokens, 'cases': cases,
                'source_evidence': source_evidence()}
    write_json(directory / 'manifest.json', manifest)
    key = Path(args.key_file).read_text().strip()
    if not key:
        raise RuntimeError('Empty service key file')
    client = Client(args.base_url, key, directory, args.timeout)
    results = []
    for case in cases:
        nonce = 'quality-target-' + uuid.uuid4().hex
        chain = target_chain(client, case, args.model, args.max_tokens, nonce + '-chain')
        record = {'label': case['label'], 'chain': chain}
        if not args.no_normal_comparison:
            route, body = request_body(case, args.model, args.max_tokens, nonce + '-normal')
            response = client(route, body)
            normal = extract(route, response, case.get('prompt_token_ids'))
            if normal['prompt_token_ids'] != chain['prompt_token_ids']:
                raise RuntimeError('Normal and target-only request rendered different prompt IDs')
            record['normal'] = {'request': body, 'response': response, 'parsed': normal}
            record['first_token_id_divergence'] = divergence(chain['generated_token_ids'], normal['token_ids'])
            record['exact_token_id_agreement'] = record['first_token_id_divergence'] is None
        if 'expected' in case:
            record['expected'] = str(case['expected'])
            # Exact known-answer sanity is separate from baseline agreement.
            record['chain_known_answer_exact'] = chain['text_fragments_joined'].strip() == record['expected']
            if 'normal' in record:
                record['normal_known_answer_exact'] = record['normal']['parsed']['text'].strip() == record['expected']
        results.append(record)
        write_json(directory / 'result.json', {'completed': False, 'cases': results})
        print(json.dumps({'case': case['label'], 'actual_prompt_tokens': len(chain['prompt_token_ids']),
                          'target_tokens': len(chain['generated_token_ids']),
                          'first_divergence': record.get('first_token_id_divergence'),
                          'chain_known_answer_exact': record.get('chain_known_answer_exact')}, ensure_ascii=False), flush=True)
    manifest['finished'] = time.time()
    write_json(directory / 'manifest.json', manifest)
    write_json(directory / 'result.json', {'completed': True, 'cases': results,
               'limitations': 'Canary only. Greedy differences near ties and known-answer errors require an unchanged-target reference; neither HTTP success nor agreement proves broad quality.'})


def self_test():
    calls = []
    generated = [51, 52, 53]
    def fake(route, body):
        index = len(calls)
        calls.append(deepcopy(body))
        ids = [generated[index]]
        prompt = [1, 2, 3] if index == 0 else body['prompt']
        choice = {'token_ids': ids, 'finish_reason': 'stop' if index == 2 else 'length',
                  'logprobs': {'token_logprobs': [-0.1], 'top_logprobs': [{'a': -0.1, 'b': -2.0}]},
                  'text': str(index + 1), 'prompt_token_ids': prompt}
        if route.endswith('/chat/completions'):
            choice.update(message={'content': str(index + 1)}, logprobs={'content': [{'logprob': -0.1, 'top_logprobs': [{'logprob': -0.1}, {'logprob': -2.0}]}]})
            return {'choices': [choice], 'prompt_token_ids': prompt}
        return {'choices': [choice]}
    chain = target_chain(fake, {'prompt': 'test'}, 'model', 32, 'isolated')
    assert chain['generated_token_ids'] == generated and len(calls) == 3
    assert calls[1]['prompt'] == [1, 2, 3, 51] and calls[2]['prompt'] == [1, 2, 3, 51, 52]
    assert all(call['max_tokens'] == 1 for call in calls)
    assert all('disable_spec_decode' not in call for call in calls)
    assert divergence([1, 2], [1, 3]) == 1 and divergence([1], [1, 2]) == 1
    assert divergence([1, 2], [1, 2]) is None
    try:
        extract('/v1/completions', {'choices': [{'token_ids': [3], 'prompt_token_ids': [99], 'logprobs': {}}]}, [1])
    except RuntimeError:
        pass
    else:
        raise AssertionError('Retokenization guard failed')
    print('CPU self-test PASS: integer continuation, max1, stop, divergence, prompt-ID guard')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--run-http', action='store_true', help='Explicitly enable model requests; run only after official bench drains')
    parser.add_argument('--directory', help='New output directory; existing directories are rejected')
    parser.add_argument('--cases', help='JSON list of {label,prompt,expected?} or {label,prompt_token_ids,expected?}; supports exact long inputs')
    parser.add_argument('--model', default='deepseek-v4-flash')
    parser.add_argument('--base-url', default='http://127.0.0.1:18007')
    parser.add_argument('--key-file', default=str(TASK / 'runtime/bench-model-key'))
    parser.add_argument('--max-tokens', type=int, default=24)
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--no-normal-comparison', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    if args.run_http:
        if not args.directory or not 1 <= args.max_tokens <= 64:
            parser.error('--run-http requires --directory and max-tokens in [1,64]')
        run(args)
    elif not args.self_test:
        parser.error('Choose --self-test or explicitly --run-http; no requests were sent')


if __name__ == '__main__':
    main()

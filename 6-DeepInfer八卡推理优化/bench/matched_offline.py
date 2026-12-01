"""Measure actual completed tokens for a synchronized eight GPU offline batch.

This measures engine batch throughput. It is not an HTTP serving benchmark.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = os.environ.get('DEEPINFER_HF_MODEL_DIR', str(ROOT.parent / 'models/DeepSeek-V4.1-Flash-1017'))
sys.path.insert(0, str(Path(os.environ.get('DEEPINFER_SOURCE', ROOT / 'src/DeepInfer')) / 'examples'))
from _config import create_llm, setup_common_env


def worker(rank: int, count: int, input_len: int, output_len: int, barrier, outdir: str) -> None:
    setup_common_env(model_name=MODEL,
                     sampler_force_topk=1024, set_override_experts=True, enable_eplb=True)
    model = MODEL
    llm = create_llm(model, rank, ep_size=8, cp_size=1,
                     data_parallel_size=8, max_num_batched_tokens=8192,
                     max_model_len=32768, max_num_seqs=count,
                     gpu_memory_utilization=0.85,
                     lookahead_tokens=min(1, int(os.getenv('DEEPINFER_USE_NEXTN_DECODE', '5'))))
    from deepinfer.sampling_params import SamplingParams
    tokenizer = llm.get_tokenizer()
    rng = random.Random(20261201 + rank)
    words = ['analysis', 'system', 'network', 'model', 'research', 'compute',
             'training', 'inference', 'science', 'memory', 'data', 'design']
    prompts = []
    for _ in range(count):
        pieces = [rng.choice(words) for _ in range(input_len * 2)]
        ids = tokenizer.encode(' '.join(pieces), add_special_tokens=False)
        if len(ids) < input_len:
            raise RuntimeError(f'input construction too short: {len(ids)}')
        prompts.append(ids[:input_len])
    params = [SamplingParams(temperature=1, top_p=1, ignore_eos=True,
                             max_tokens=output_len, seq_seed=rank * count + i)
              for i in range(count)]
    barrier.wait(timeout=1800)
    started = time.time()
    outputs = llm.generate(prompt_token_ids=prompts, sampling_params=params, use_tqdm=False)
    ended = time.time()
    counts = [len(x) for x in outputs]
    if len(counts) != count or any(x != output_len for x in counts):
        raise RuntimeError(f'rank {rank}: incomplete outputs {counts}')
    accepted = sum(sum(x.accept_tok for x in output) for output in outputs)
    drafted = sum(sum(x.draft_tok for x in output) for output in outputs)
    result = dict(rank=rank, started=started, ended=ended, input_tokens=count*input_len,
                  output_tokens=sum(counts), accept_tok=accepted, draft_tok=drafted,
                  output_lengths=counts)
    Path(outdir, f'rank-{rank}.json').write_text(json.dumps(result, indent=2))
    llm.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument('--requests', type=int, default=128)
    p.add_argument('--input-len', type=int, default=1024)
    p.add_argument('--output-len', type=int, default=1024)
    p.add_argument('--outdir', required=True)
    args = p.parse_args()
    if args.requests % 8:
        p.error('--requests must be divisible by 8')
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    ctx = mp.get_context('spawn')
    barrier = ctx.Barrier(8)
    procs = [ctx.Process(target=worker, args=(r, args.requests//8, args.input_len,
                                               args.output_len, barrier, str(outdir))) for r in range(8)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join()
    failures = {r: proc.exitcode for r, proc in enumerate(procs) if proc.exitcode != 0}
    if failures:
        raise RuntimeError(f'rank failures: {failures}')
    rows = [json.loads((outdir / f'rank-{r}.json').read_text()) for r in range(8)]
    duration = max(row['ended'] for row in rows) - min(row['started'] for row in rows)
    summary = dict(requests=args.requests, input_len=args.input_len, output_len=args.output_len,
                   duration_s=duration, input_tokens=sum(row['input_tokens'] for row in rows),
                   output_tokens=sum(row['output_tokens'] for row in rows),
                   output_tokens_per_s=sum(row['output_tokens'] for row in rows)/duration,
                   ranks=rows)
    (outdir / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'ranks'}, indent=2), flush=True)


if __name__ == '__main__':
    main()

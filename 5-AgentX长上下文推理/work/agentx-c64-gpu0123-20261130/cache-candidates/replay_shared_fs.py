#!/usr/bin/env python3
"""Run the original SharedFS replay against the isolated AgentX GPU0-3 service.

Default is a dry run: no file reads, network, process probes or GPU queries.
Only --run issues requests. No service starts, signals or source modifications.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from urllib.request import urlopen

ROOT = Path('/home/zoujiarui/aiinfra/task4')
BASE = 'http://127.0.0.1:18121'
SOURCE_PINS = {
    'work/peak006-nccl-ab/replay_agentx_shared_fs_offload.py': '309309b445a9ddf79d29065dc3b78a106a7fc4da5560b4d97b6721562eb123a0',
    'work/peak006-nccl-ab/replay_swa_branch.py': '0476bce12f92b0a9c1aa8ada74ee994dd4ff2fe93a37ff366196484bdcb83f02',
    'scripts/replay_agentx_peak006_mixed.py': 'b414b38338c4fffa2f817ada2f44960bfb1b616d640dbafa0e65c1d1adb5b245',
    'scripts/screen_qnorm_long_history.py': '4ac27864c0c41b86d4dc2342989a1e91ee5ee20926c9138786f1bf2c41934b8d',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def opt(argv, name):
    if argv.count(name) != 1:
        raise ValueError('Expected one service option: ' + name)
    return argv[argv.index(name) + 1]


def validated_paths(service_dir, output):
    service_dir = Path(service_dir).resolve()
    output = Path(output).resolve()
    if service_dir.parent != (ROOT/'results').resolve() or not re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+', service_dir.name):
        raise ValueError('Bind the isolated AgentX2000 service directory')
    if output == service_dir or not output.is_relative_to(service_dir):
        raise ValueError('Use a fresh replay subdirectory under the bound service')
    return service_dir, output


def read_proc(pid):
    proc = Path('/proc')/str(pid)
    if proc.stat().st_uid != os.getuid():
        raise RuntimeError('Service/worker process owner differs')
    ticks = int((proc/'stat').read_text().rsplit(')',1)[1].split()[19])
    argv = (proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    # Only named configuration values are compared below; process environment is never logged.
    env = dict(x.split(b'=',1) for x in (proc/'environ').read_bytes().split(b'\0') if b'=' in x)
    return ticks, argv, env


def lineage(pid,ancestor):
    chain=[]
    for _ in range(12):
        if pid==ancestor:return chain
        proc=Path('/proc')/str(pid)
        stat=(proc/'stat').read_text().rsplit(')',1)[1].split()
        parent=int(stat[1])
        if parent<=1 or parent==pid:break
        chain.append(parent);pid=parent
    raise RuntimeError('Recorded GPU worker is not a descendant of the bound launcher')


def identity_snapshot(directory, *, live):
    directory, _ = validated_paths(directory, Path(directory)/'unused-path-validation')
    cfg = json.loads((directory/'effective-config.json').read_text())
    launch = json.loads((directory/'launch.json').read_text())
    argv, env = cfg['argv'], cfg['environment']
    if (cfg['id'] != directory.name or launch['id'] != directory.name
            or cfg['gpu_ids'] != [0,1,2,3] or launch['gpu_ids'] != [0,1,2,3]
            or env.get('CUDA_VISIBLE_DEVICES') != '0,1,2,3'):
        raise RuntimeError('Physical GPU/run identity differs')
    if opt(argv,'--port') != '18121' or opt(argv,'--served-model-name') != 'deepseek-v4-flash':
        raise RuntimeError('Dedicated port/model differs')
    if ('DeepSeek-V4-Flash-0731' not in ' '.join(argv)
            or env.get('TASK4_LAUNCH_GENERATION') != directory.name
            or env.get('TASK4_WORKLOAD_SNAPSHOT_ROOT') != str(directory/'workload-snapshots')):
        raise RuntimeError('Model/generation routing state differs')
    manifest = json.loads((directory/'source-manifest.json').read_text())
    if not manifest:
        raise RuntimeError('Missing service source lock')
    for name, want in manifest.items():
        if not Path(name).is_file() or sha(name) != want:
            raise RuntimeError('Locked source changed: ' + name)
    result = dict(run=directory.name, pid=launch['pid'], start_ticks=launch['start_ticks'],
                  gpu_ids=[0,1,2,3], port=18121, config_sha256=sha(directory/'effective-config.json'),
                  source_manifest_sha256=sha(directory/'source-manifest.json'))
    if not live:
        return result
    ticks, actual_argv, actual_env = read_proc(launch['pid'])
    if ticks != launch['start_ticks'] or actual_argv != argv:
        raise RuntimeError('Service PID/startticks/argv differs')
    if any(actual_env.get(k.encode()) != v.encode() for k,v in env.items()):
        raise RuntimeError('Live configured service environment differs')
    markers = [json.loads(line.split('[task4-indexer-call-cap] ',1)[1])
               for line in (directory/'service.log').read_text().splitlines()
               if '[task4-indexer-call-cap] ' in line]
    if (len(markers) != 4 or {m['data_parallel_rank'] for m in markers} != set(range(4))
            or any(not m['active'] or m['launch_generation'] != directory.name
                   or m['installer']['cap_bytes'] != 268435456 for m in markers)):
        raise RuntimeError('Four worker activation identities differ')
    worker_ticks = {}
    for m in markers:
        tick, _worker_argv, worker_env = read_proc(m['pid'])
        rank=m['data_parallel_rank']
        if _worker_argv != [f'VLLM::Worker_DP{rank}_EP{rank}']:
            raise RuntimeError('Worker process title/rank differs')
        if worker_env.get(b'CUDA_VISIBLE_DEVICES') != b'0,1,2,3':
            raise RuntimeError('Worker physical GPU mask differs')
        observed_env={k:None if worker_env.get(k.encode()) is None else worker_env[k.encode()].decode()
                      for k in env}
        # /proc/environ reports exec-time storage and misses Python os.environ updates.
        # Runtime generation is established by the activation marker; retain the named
        # exec-environment fingerprint before/after without pretending it equals runtime.
        worker_ticks[str(m['pid'])] = dict(start_ticks=tick,
            argv_sha256=hashlib.sha256(json.dumps(_worker_argv,separators=(',',':')).encode()).hexdigest(),
            exec_named_env_sha256=hashlib.sha256(json.dumps(observed_env,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            exec_env_keys_differ_from_config=sorted(k for k,v in observed_env.items() if v!=env[k]),
            parent_chain=lineage(m['pid'],launch['pid']))
    # Scope both probes to physical GPUs 0-3. Never query, signal or allocate GPU4-7.
    uuids = [x.strip() for x in subprocess.check_output(
        ['nvidia-smi','-i','0,1,2,3','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()]
    rows = subprocess.check_output(
        ['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    observed = {u.strip():int(p.strip()) for p,u in (row.split(',') for row in rows)}
    expected = {uuids[m['data_parallel_rank']]:m['pid'] for m in markers}
    if len(uuids) != 4 or len(rows) != 4 or observed != expected:
        raise RuntimeError('Physical GPU0-3 worker mapping differs')
    with urlopen(BASE+'/health',timeout=20) as response:
        response.read()
    with urlopen(BASE+'/v1/models',timeout=20) as response:
        models = json.load(response)
    if 'deepseek-v4-flash' not in {m['id'] for m in models['data']}:
        raise RuntimeError('Dedicated service model identity differs')
    result['worker_start_ticks'] = worker_ticks
    return result


def import_original():
    for name,digest in SOURCE_PINS.items():
        if sha(ROOT/name) != digest:
            raise RuntimeError('Original replay source changed: ' + name)
    for name in ('replay_agentx_shared_fs_offload','replay_swa_branch','replay_agentx_peak006_mixed','screen_qnorm_long_history'):
        if name in sys.modules:
            raise RuntimeError('Original replay module already imported: ' + name)
    # The common Replay is under scripts; both directories are original read-only sources.
    sys.path[:0] = [str(ROOT/'work/peak006-nccl-ab'), str(ROOT/'scripts')]
    module = importlib.import_module('replay_agentx_shared_fs_offload')
    for name,relative in (
        ('replay_agentx_shared_fs_offload','work/peak006-nccl-ab/replay_agentx_shared_fs_offload.py'),
        ('replay_swa_branch','work/peak006-nccl-ab/replay_swa_branch.py'),
        ('replay_agentx_peak006_mixed','scripts/replay_agentx_peak006_mixed.py'),
        ('screen_qnorm_long_history','scripts/screen_qnorm_long_history.py'),
    ):
        if Path(sys.modules[name].__file__).resolve() != (ROOT/relative).resolve():
            raise RuntimeError('Original replay import resolved elsewhere: ' + name)
    return module


def qualify_summary(summary):
    rows = summary.get('output_comparisons',[])
    checks = dict(
        cache=summary.get('passed_cache_checks') is True,
        four_output_pairs=len(rows)==4,
        source_ranks={r.get('source_rank') for r in rows}==set(range(4)),
        target_ranks={r.get('target_rank') for r in rows}==set(range(4)),
        cross_matches_isolated=len(rows)==4 and all(r.get('cross_matches_isolated') is True for r in rows),
    )
    return dict(checks=checks, passed=all(checks.values()))


def qualify_ledger(path):
    rows=[json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    phases=('source_prime','cross_rank','same_rank_extension','fresh_salt')
    checks={'sixteen_requests':len(rows)==16}
    for phase in phases:
        selected=[r for r in rows if r.get('phase')==phase]
        expected=1 if phase=='source_prime' else 32
        checks[phase+'_complete']=len(selected)==4 and {r.get('rank') for r in selected}==set(range(4)) and all(
            r.get('ok') is True and r.get('sse_done') is True and r.get('finish_reason')=='length'
            and r.get('output_requested')==expected and r.get('emitted_token_ids')==expected
            and len(r.get('output_token_ids',[]))==expected
            and r.get('output_ids_sha256')==hashlib.sha256(b''.join(
                t.to_bytes(4,'little') for t in r['output_token_ids'])).hexdigest()
            for r in selected)
    comparisons=[]
    for rank in range(4):
        cross=[r for r in rows if r.get('phase')=='cross_rank' and r.get('rank')==rank]
        fresh=[r for r in rows if r.get('phase')=='fresh_salt' and r.get('rank')==rank]
        if len(cross)==len(fresh)==1:
            a,b=cross[0].get('output_token_ids',[]),fresh[0].get('output_token_ids',[])
            first=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
            comparisons.append(dict(rank=rank,exact_equal=a==b and len(a)==32,
                first_divergent_token=first,
                cross_token=None if first is None else a[first],fresh_token=None if first is None else b[first]))
    checks['full_token_sequences_equal']=len(comparisons)==4 and all(x['exact_equal'] for x in comparisons)
    return dict(checks=checks,passed=all(checks.values()),output_comparisons=comparisons)


def replay_class(native):
    class IsolatedSharedFSReplay(native.SharedFSReplay):
        def __init__(self,args,initial):
            super().__init__(args)
            self._initial_identity = initial

        def service_pid(self):
            current = identity_snapshot(self.args.service_dir,live=True)
            if current != self._initial_identity:
                raise RuntimeError('Bound service or worker generation changed')
            return current['pid']

        def http(self,path,data=None,*,rank=None,timeout=10):
            if self.service != BASE or path not in ('/metrics','/tokenize','/v1/completions'):
                raise RuntimeError('Replay HTTP endpoint outside the dedicated service')
            if rank is not None and rank not in range(4):
                raise RuntimeError('Invalid logical rank')
            return super().http(path,data,rank=rank,timeout=timeout)
    return IsolatedSharedFSReplay


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--service-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--context',type=int,choices=(32768,65536,98304),default=65536)
    parser.add_argument('--settle-s',type=float,default=8.)
    parser.add_argument('--expect-cross-rank',action='store_true')
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    args.service_dir,args.output=validated_paths(args.service_dir,args.output)
    if not 0 <= args.settle_s <= 30:
        parser.error('Settle delay must be 0-30 seconds')
    if not args.run:
        print(json.dumps(dict(run=False,service=BASE,service_dir=str(args.service_dir),output=str(args.output),
            context=args.context,branch_shared_tokens=args.context-8192,output_tokens=32,
            expect_cross_rank=args.expect_cross_rank,gpu_ids=[0,1,2,3],network_used=False,
            files_read=False,gpu_probed=False,source_pins=SOURCE_PINS),indent=2))
        return 0
    initial=identity_snapshot(args.service_dir,live=True)
    native=import_original()
    args.service_run=args.service_dir.name
    args.service=BASE
    args.token_ids=True
    args.record_output_token_ids=True
    replay=replay_class(native)(args,initial)
    # Reserve the evidence directory atomically. Every partial request/error remains here.
    args.output.mkdir(parents=True,exist_ok=False)
    native.json_write(args.output/'service-lock-before.json',initial)
    native.json_write(args.output/'helper-manifest.json',dict(script_sha256=sha(__file__),
        original_source_pins=SOURCE_PINS,physical_gpus=[0,1,2,3],service=BASE,
        record_output_token_ids=True,body_generation='unchanged native SharedFSReplay.run',
        classification='local KV correctness replay; not official AgentX performance'))
    try:
        native.ensure_idle(replay.snapshot('before_replay'))
        native_passed=replay.run(initial['pid'])
        raw=(args.output/'summary.json').read_bytes()
        (args.output/'native-summary.json').write_bytes(raw)
        summary=json.loads(raw)
        qualification=qualify_summary(summary)
        qualification['ledger']=qualify_ledger(args.output/'requests.jsonl')
        qualification['native_return']=bool(native_passed)
        qualification['passed']=qualification['passed'] and bool(native_passed) and qualification['ledger']['passed']
        qualification['native_summary_sha256']=hashlib.sha256(raw).hexdigest()
        native.json_write(args.output/'qualification.json',qualification)
        final=identity_snapshot(args.service_dir,live=True)
        native.json_write(args.output/'service-lock-after.json',final)
        if final != initial:
            raise RuntimeError('Service generation changed across replay')
        if not qualification['passed']:
            raise RuntimeError('Cache/output qualification failed; raw outputs retained')
        print(json.dumps(dict(passed=True,directory=str(args.output),qualification=qualification)),flush=True)
        return 0
    except BaseException:
        # Preserve a final identity observation even if the replay failed midway.
        try:
            final=identity_snapshot(args.service_dir,live=True)
            native.json_write(args.output/'service-lock-after.json',final)
        except BaseException:
            native.json_write(args.output/'service-lock-after-error.json',dict(error=traceback.format_exc()))
        native.json_write(args.output/'failure.json',dict(passed=False,unix=time.time(),traceback=traceback.format_exc(),
            results_preserved=True,service_stopped=False,other_gpus_touched=False))
        raise


if __name__=='__main__':
    raise SystemExit(main())

"""Live GPU4-7 identity adapted from immutable SharedFS helper; no GPU allocation."""
import hashlib,json,os,re,subprocess
from pathlib import Path
from urllib.request import urlopen
ROOT=Path('/home/zoujiarui/aiinfra/task4')
NEW=Path(__file__).resolve().parents[1]
BASE='http://127.0.0.1:18131'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def opt(argv,name):
 if argv.count(name)!=1:raise ValueError('Exactly one option '+name)
 return argv[argv.index(name)+1]
def validated_paths(service_dir,output):
 d=Path(service_dir).resolve();o=Path(output).resolve()
 if d.parent!=ROOT/'results' or not re.fullmatch(r'agentx-2000-pvnosplit4567-[A-Za-z0-9_-]+',d.name):raise ValueError('Fresh AgentX generation required')
 if o==d or not o.is_relative_to(d):raise ValueError('Fresh evidence under bound run')
 return d,o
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
            or cfg['gpu_ids'] != [4,5,6,7] or launch['gpu_ids'] != [4,5,6,7]
            or env.get('CUDA_VISIBLE_DEVICES') != '4,5,6,7'):
        raise RuntimeError('Physical GPU/run identity differs')
    if opt(argv,'--port') != '18131' or opt(argv,'--served-model-name') != 'deepseek-v4-flash':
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
                  gpu_ids=[4,5,6,7], port=18131, config_sha256=sha(directory/'effective-config.json'),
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
        if worker_env.get(b'CUDA_VISIBLE_DEVICES') != b'4,5,6,7':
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
    # Both read-only GPU identity probes are scoped strictly to physical GPUs 4-7.
    uuids = [x.strip() for x in subprocess.check_output(
        ['nvidia-smi','-i','4,5,6,7','--query-gpu=uuid','--format=csv,noheader'],text=True).splitlines()]
    rows = subprocess.check_output(
        ['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True).splitlines()
    observed = {u.strip():int(p.strip()) for p,u in (row.split(',') for row in rows)}
    expected = {uuids[m['data_parallel_rank']]:m['pid'] for m in markers}
    if len(uuids) != 4 or len(rows) != 4 or observed != expected:
        raise RuntimeError('Physical GPU4-7 worker mapping differs')
    with urlopen(BASE+'/health',timeout=20) as response:
        response.read()
    with urlopen(BASE+'/v1/models',timeout=20) as response:
        models = json.load(response)
    if 'deepseek-v4-flash' not in {m['id'] for m in models['data']}:
        raise RuntimeError('Dedicated service model identity differs')
    result['worker_start_ticks'] = worker_ticks
    return result

def snapshot(directory,*,live=True):
 d=Path(directory).resolve();cfg=json.loads((d/'effective-config.json').read_text());env=cfg['environment'];argv=cfg['argv']
 if env.get('TASK4_LAUNCH_GENERATION')!=d.name:raise RuntimeError('Actual launch generation')
 if env.get('TASK4_NO_SPLIT')!='1':raise RuntimeError('Explicit honest no-split scheduling required')
 if env.get('TASK4_NATIVE_PV')!='1'or env.get('TASK4_ATTENTION_NATIVE_LOAD')!='1':raise RuntimeError('Honest original nativePV optins required')
 if opt(argv,'--worker-extension-cls')!='pv4567.worker.NativePVNoSplitWorker':raise RuntimeError('No-ragged worker required')
 if any(env.get(k)=='1' for k in ('TASK4_NATIVE_RAGGED','TASK4_PACKET_DBO')):raise RuntimeError('Explicit no-ragged/native-BF16/packet-off required')
 for k in ('TASK4_NATIVE_DBO','TASK4_TARGET_PROBE','TASK4_PREFILL_NO_RAGGED','TASK4_TILED_DECODE','TASK4_PREFILL_TILED','TASK4_NATIVE_CACHE'):
  if env.get(k)!='1':raise RuntimeError('Missing actual stable feature '+k)
 expected={'--tensor-parallel-size':'1','--data-parallel-size':'4','--pipeline-parallel-size':'1','--max-num-seqs':'32','--max-num-batched-tokens':'8576','--dbo-decode-token-threshold':'256','--dbo-prefill-token-threshold':'256','--max-model-len':'327680'}
 for k,v in expected.items():
  if opt(argv,k)!=v:raise RuntimeError('Stable configuration drift '+k)
 spec=json.loads(opt(argv,'--speculative-config'))
 if spec.get('method')!='dspark' or spec.get('num_speculative_tokens')!=5:raise RuntimeError('Exact K5 speculation')
 if '--enable-dbo' not in argv or '--enable-expert-parallel' not in argv:raise RuntimeError('Original EP4 core metadata plus explicit no-split hook required')
 for p in d.glob('agentx-c64-*/terminal-or-latest-status.json'):
  if json.loads(p.read_text()).get('status') not in ('completed','failed','cancelled','canceled'):raise RuntimeError('No active formal benchmark during quality')
 locked=json.loads((d/'source-manifest.json').read_text())
 for path,want in json.loads((NEW/'parent-nosplit-pins.json').read_text()).items():
  if sha(path)!=want or locked.get(path)!=want:raise RuntimeError('Exact parent no-split source missing or changed '+path)
 for p in (NEW/'entry.py',NEW/'device_rebind.py',NEW/'device-sources.json',NEW/'launch.py'):
  if locked.get(str(p))!=sha(p):raise RuntimeError('Migration bootstrap not launch-pinned '+str(p))
 rows=json.loads((NEW/'device-sources.json').read_text())
 for name,row in rows.items():
  raw=Path(row['path']).read_bytes()
  if sha(row['path'])!=row['original_sha256'] or raw.decode().count("'0,1,2,3'")!=row['changes']:raise RuntimeError('Device migration original source changed '+name)
  changed=raw.decode().replace("'0,1,2,3'","'4,5,6,7'")
  if row.get("worker_identity_change"):changed=changed.replace("raggedoff.worker.PrefillNoRaggedWorker","pv4567.worker.NativePVNoSplitWorker")
  if hashlib.sha256(changed.encode()).hexdigest()!=row['executed_sha256']:raise RuntimeError('Device migration executed source changed '+name)
 return identity_snapshot(d,live=live)

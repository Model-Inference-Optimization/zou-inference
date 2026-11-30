"""Launch one task4 service with process-generation-local coordinator state."""
from pathlib import Path
import datetime, hashlib, json, os, re, socket, subprocess, sys, tempfile

ROOT = Path('/home/zoujiarui/aiinfra/task4')

def prepare_phase_environment(environment, root, run_id):
    env = environment.copy()
    if env.get('TASK3_PHASE_COORD') != '1':
        return env, None
    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_id):
        raise ValueError('Invalid run id')
    base = root / 'runtime/cache/phase-launches'
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=run_id+'-', dir=base))
    # Never reuse the config path: its epoch belongs to a previous process generation.
    env['TASK3_PHASE_RUN_DIR'] = str(directory)
    return env, directory

def main():
    config_name = sys.argv[1] if len(sys.argv) > 1 else 'candidate-001.json'
    if Path(config_name).name != config_name:
        raise ValueError('Expected config basename')
    cfg_path = ROOT / 'configs' / config_name
    cfg = json.loads(cfg_path.read_text())
    if cfg['gpu_ids'] != [4,5,6,7] or cfg['environment'].get('CUDA_VISIBLE_DEVICES') != '4,5,6,7':
        raise RuntimeError('Invalid GPU allocation')
    env = os.environ.copy()
    env.update(cfg['environment'])
    for key in list(env):
        if any(x in key.upper() for x in ('API_KEY','API_TOKEN','ANTHROPIC_AUTH','OPENAI_KEY','BENCH_API')):
            del env[key]
    gpu_pids = subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if gpu_pids:
        raise RuntimeError('GPU allocation still occupied; inspect exact ownership')
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1',8001)) == 0:
            raise RuntimeError('Port 8001 already occupied')
    log = Path(cfg['log']).resolve()
    if not log.is_relative_to(ROOT/'results'):
        raise ValueError('Log must be under task4/results')
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.exists() or (log.parent/'launch.json').exists():
        raise RuntimeError('Use a fresh result directory per launch; existing evidence preserved')
    env, phase_dir = prepare_phase_environment(env, ROOT, cfg['id'])
    effective = dict(cfg)
    effective['environment'] = dict(cfg['environment'])
    if phase_dir:
        effective['environment']['TASK3_PHASE_RUN_DIR'] = str(phase_dir)
    (log.parent/'effective-config.json').write_text(json.dumps(effective,indent=2))
    with log.open('xb',buffering=0) as output:
        proc = subprocess.Popen(cfg['argv'],env=env,cwd=cfg['cwd'],stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
    launch = {'pid':proc.pid,'id':cfg['id'],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_ids':cfg['gpu_ids'],'config':'configs/'+config_name,'config_sha256':hashlib.sha256(cfg_path.read_bytes()).hexdigest(),'log':str(log),'phase_run_dir':str(phase_dir) if phase_dir else None,'effective_config':str(log.parent/'effective-config.json')}
    (log.parent/'launch.json').write_text(json.dumps(launch,indent=2))
    state_path = ROOT/'docs/state.json'
    state = json.loads(state_path.read_text())
    state.update(status='service-starting',active_service=cfg['id'],active_launch=str(log.parent/'launch.json'),reference_pid=proc.pid,active_job=None,active_profile=None,baseline_completed=[],local_controller_session=None,monitoring='Awaiting health and coordinator activation verification',updated_utc=launch['started_utc'])
    state_path.write_text(json.dumps(state,indent=2))
    print(json.dumps(launch))

if __name__ == '__main__':
    main()

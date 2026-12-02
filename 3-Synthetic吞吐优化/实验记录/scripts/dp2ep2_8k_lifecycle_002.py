"""Root-run lifecycle owns exactly2independentEP2modelPGIDs and1proxyPGID."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,signal,socket,subprocess,time,urllib.request
ROOT=Path(__file__).resolve().parents[1];RUN='true-replicas-dp2ep2-8k-002';OUT=ROOT/'results'/RUN
PYTHON='/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def save(path,value):
    with path.open('x') as stream:json.dump(value,stream,indent=2)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sanitized(extra):
    env={k:os.environ[k] for k in ('HOME','USER','LOGNAME','LANG','LC_ALL','LC_CTYPE','TZ') if k in os.environ};env.update(extra);return env
def workers():
    raw=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    return [(gpu.strip(),int(pid.strip())) for gpu,pid in (line.split(',') for line in raw.splitlines())]
def live(record):
    pid=record['pid'];assert os.getpgid(pid)==record['pgid']==pid
    cmd=[x.decode() for x in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if x]
    assert cmd==record['argv'],('owned argv changed',record['role'],cmd)
    return pid

def start():
    manifest=load(OUT/'prepared-manifest.json');assert manifest['CPU_validated'] and not manifest['launched']
    for rel,digest in manifest['pins'].items():assert sha(ROOT/rel)==digest,('source changed',rel)
    assert not (OUT/'launch.json').exists() and not (OUT/'lifecycle-start.json').exists()
    for port in (18011,18021,18022,29641,29642,29643,29644):
        with socket.socket() as sock:assert sock.connect_ex(('127.0.0.1',port))!=0,('port occupied',port)
    assert not workers(),'physicalGPU0-3 occupied; no processes signalled'
    children=[]
    try:
        for index in range(2):
            path=ROOT/'configs'/(RUN+f'-replica{index}.json');config=load(path);env=sanitized(config['environment'])
            assert env['CUDA_VISIBLE_DEVICES']==('0,1' if index==0 else '2,3') and env['TASK4_RUNTIME']=='0'
            assert env['PYTHONPATH']==str(ROOT/'runtime/patches') and env['TASK3_ENABLE_B12X_EP_RESEARCH']=='1' and not any(k.startswith('TASK3_') and k!='TASK3_ENABLE_B12X_EP_RESEARCH' for k in env)
            assert len(env['TMPDIR'].encode())+37<=107
            logfile=Path(config['log'])
            with logfile.open('xb',buffering=0) as output:
                child=subprocess.Popen(['taskset','-c','0-95',*config['argv']],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
            row={'role':f'replica{index}','pid':child.pid,'pgid':os.getpgid(child.pid),'argv':config['argv'],'physical_GPUs':config['gpu_ids'],'port':18021+index,'config_sha256':sha(path),'UTC':now()};assert row['pgid']==child.pid;children.append(row);save(logfile.parent/'launch.json',row)
        proxy=[PYTHON,str(ROOT/'scripts/true_replicas_proxy_001.py'),'--host','127.0.0.1','--port','18011','--upstreams','http://127.0.0.1:18021','http://127.0.0.1:18022']
        env=sanitized({'PATH':str(Path(PYTHON).parent)+':/usr/bin:/bin','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
        with (OUT/'proxy.log').open('xb',buffering=0) as output:
            child=subprocess.Popen(proxy,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        row={'role':'proxy','pid':child.pid,'pgid':os.getpgid(child.pid),'argv':proxy,'physical_GPUs':[],'port':18011,'UTC':now()};assert row['pgid']==child.pid;children.append(row)
        record={'UTC':now(),'run':RUN,'pid':row['pid'],'pgid':row['pgid'],'gpu_ids':[0,1,2,3],'config':str(ROOT/'configs'/(RUN+'.json')),'config_sha256':sha(ROOT/'configs'/(RUN+'.json')),'children':children,'source_manifest_sha256':sha(OUT/'prepared-manifest.json'),'proxy_transparent':True,'health_requires_both_replicas':True}
        save(OUT/'launch.json',record);save(OUT/'lifecycle-start.json',record);print(json.dumps(record),flush=True)
    except BaseException:
        save(OUT/'startup-failed-owned-children.json',{'UTC':now(),'children':children})
        # Roll back only groups just created by this invocation, never unrelatedGPUprocesses.
        for row in reversed(children):
            try:
                if os.getpgid(row['pid'])==row['pgid']==row['pid']:os.killpg(row['pid'],signal.SIGTERM)
            except ProcessLookupError:pass
        raise

def stop(roundname):
    assert roundname and all(c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_' for c in roundname)
    launch=load(OUT/'launch.json');assert launch['run']==RUN and sha(ROOT/'configs'/(RUN+'.json'))==launch['config_sha256']
    for row in launch['children']:live(row)
    rd=OUT/roundname;assert load(rd/'terminal-status.json')['status']=='completed'
    artifacts=load(rd/'artifact-manifest.json');assert len(artifacts)==len({x['name'] for x in artifacts})==8
    for item in artifacts:
        assert Path(item['name']).name==item['name'];path=rd/item['name'];assert path.stat().st_size==item['bytes'] and sha(path)==item['stored_sha256']
    metric_evidence=[]
    for index in range(2):
        with urllib.request.urlopen(f'http://127.0.0.1:{18021+index}/metrics',timeout=10) as stream:text=stream.read().decode()
        rows=[x for x in text.splitlines() if x.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
        assert len(rows)==4 and all(float(x.split()[-1])==0 for x in rows),('replica not idle',index,rows);metric_evidence.append({'replica':index,'metrics':rows})
    current=workers();assert len(current)==4 and len({x[0] for x in current})==4
    modelgroups={x['pgid'] for x in launch['children'] if x['role'].startswith('replica')}
    assert all(os.getpgid(pid) in modelgroups for _,pid in current)
    assert all(sum(os.getpgid(pid)==group for _,pid in current)==2 for group in modelgroups)
    save(OUT/('owned-stop-'+str(time.time_ns())+'.json'),{'UTC':now(),'children':launch['children'],'GPU_workers':current,'upstream_idle':metric_evidence,'formal_artifact_manifest_sha256':sha(rd/'artifact-manifest.json'),'signal':'SIGTERM'})
    for row in reversed(launch['children']):os.killpg(live(row),signal.SIGTERM)
    for _ in range(30):
        if not workers():break
        time.sleep(1)
    else:raise RuntimeError('owned groupsdidnotreleaseGPU0-3;noescalation')
    print(json.dumps({'stopped':RUN,'owned_PGIDs':[x['pgid'] for x in launch['children']],'GPU0123free':True}),flush=True)
def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['start','stop']);parser.add_argument('--round',default='synthetic-c64-01');args=parser.parse_args();start() if args.action=='start' else stop(args.round)
if __name__=='__main__':main()

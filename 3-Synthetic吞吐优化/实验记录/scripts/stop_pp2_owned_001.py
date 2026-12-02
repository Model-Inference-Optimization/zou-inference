"""Root-run stop of this idle PP2 service after completed official evidence."""
from pp2_native_common_001 import *
import argparse,datetime,signal,subprocess

def gpu_workers():
    raw=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    pairs=[]
    for line in raw.splitlines():
        gpu,pid=line.split(',');pairs.append((gpu.strip(),int(pid.strip())))
    return pairs

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--round',default='synthetic-c64-01');args=parser.parse_args();label(args.round)
    directory=ROOT/'results'/RUN;owned=identity();rounddir=directory/args.round
    assert readj(rounddir/'terminal-status.json')['status']=='completed'
    artifacts=readj(rounddir/'artifact-manifest.json');assert len(artifacts)==8,artifacts
    assert len({item['name'] for item in artifacts})==8
    for item in artifacts:
        assert Path(item['name']).name==item['name'],'artifact path escapes round'
        path=rounddir/item['name'];assert path.is_file() and path.stat().st_size==item['bytes'] and sha(path)==item['stored_sha256'],('official artifact missing or changed',item['name'])
    idle=wait_idle(timeout=5);rows=idle_series(idle);assert len(rows)==4
    pid=owned['launch']['pid'];workers=gpu_workers();assert len(workers)==4 and len({gpu for gpu,_ in workers})==4
    assert all(os.getpgid(worker)==pid for _,worker in workers)
    evidence={'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'run':RUN,'identity':owned,'round':str(rounddir),'terminal_status_sha256':sha(rounddir/'terminal-status.json'),'artifact_manifest_sha256':sha(rounddir/'artifact-manifest.json'),'idle_metrics':rows,'GPU_workers':workers,'signal':'SIGTERM','script_sha256':sha(Path(__file__))}
    record=ROOT/'records'/(RUN+'-owned-stop-'+str(time.time_ns())+'.json')
    with record.open('x') as stream:json.dump(evidence,stream,indent=2)
    os.killpg(pid,signal.SIGTERM)
    for _ in range(30):
        if not gpu_workers():break
        time.sleep(1)
    else:raise RuntimeError('owned stop did not release GPU0-3; no escalation or other process signals sent')
    print(json.dumps({'stopped':RUN,'pid':pid,'record':str(record),'physical_GPU0123_free':True}),flush=True)
if __name__=='__main__':main()

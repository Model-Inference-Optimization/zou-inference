#!/usr/bin/env python3
"""Root-invoked dedicated ingress helper. Default prints a plan; --run starts new processes."""
import argparse,datetime as dt,hashlib,importlib.util,json,os,re,socket,subprocess,time
from pathlib import Path
from urllib.request import Request,urlopen
HERE=Path(__file__).resolve().parent
TASK4=HERE.parents[2]
PYTHON=Path('/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python')
CLOUDFLARED=Path('/home/zoujiarui/aiinfra/task3/runtime/serving/claude-code/cloudflared')
AUTH=TASK4/'docs/private-handoff/2026-11-21/bench-auth.json'
TERMINAL={'completed','failed','cancelled','canceled'}
def tick(pid):return int(Path('/proc',str(pid),'stat').read_text().rsplit(')',1)[1].split()[19])
def dump(path,value):
 with path.open('x') as f:json.dump(value,f,indent=2)
def loadbench():
 spec=importlib.util.spec_from_file_location('agentx4567bench',HERE/'bench_c64.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def get_active():
 auth=json.loads(AUTH.read_text());url=auth['bench_url'].rstrip('/')+'/v1/jobs?limit=100'
 with urlopen(Request(url,headers={'Authorization':'Bearer '+auth['bench_api_token']}),timeout=30) as r:jobs=json.load(r)['jobs']
 return [{'id':x['id'],'status':x['status'],'profile':x.get('spec',{}).get('profile')} for x in jobs if x.get('status') not in TERMINAL]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--service-dir',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args()
 service=a.service_dir.resolve();m=loadbench();snapshot=m.service_snapshot(service,live=a.run)
 output=service/'ingress4567'
 gateway=[str(PYTHON),'-I','-B',str(HERE/'gateway_observe.py'),'--event-log',str(output/'events.jsonl')]
 tunnel=[str(CLOUDFLARED),'tunnel','--url','http://127.0.0.1:18132','--metrics','127.0.0.1:20248','--protocol','http2','--no-autoupdate']
 if not a.run:
  print(json.dumps({'run':False,'service':snapshot,'gateway_argv':gateway,'tunnel_argv':tunnel,'output':str(output),'credentials_read':False,'network_used':False},indent=2));return
 # A fresh ingress never replaces any current listener/process. Root must finish quality first.
 active=get_active()
 if active:raise RuntimeError('Active remote benchmark exists; ingress not started: '+json.dumps(active))
 for port in [18132,20248]:
  with socket.socket() as s:s.bind(('127.0.0.1',port))
 if not CLOUDFLARED.is_file():raise RuntimeError('Existing cloudflared executable missing')
 output.mkdir(mode=0o700)
 dump(output/'service-lock.json',snapshot)
 locks={str(HERE/name):hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ['start_ingress.py','gateway_observe.py','bench_c64.py']}
 dump(output/'source-manifest.json',locks)
 def spawn(argv,label):
  with (output/(label+'.log')).open('xb',buffering=0) as f:proc=subprocess.Popen(argv,cwd=HERE,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True,env={'HOME':str(Path.home()),'PATH':'/usr/local/bin:/usr/bin:/bin','CUDA_VISIBLE_DEVICES':'','PYTHONDONTWRITEBYTECODE':'1'})
  dump(output/(label+'-launch.json'),{'pid':proc.pid,'start_ticks':tick(proc.pid),'pgid':os.getpgid(proc.pid),'argv':argv,'utc':dt.datetime.now(dt.timezone.utc).isoformat()});return proc
 gatewayproc=spawn(gateway,'gateway')
 deadline=time.monotonic()+20
 while time.monotonic()<deadline:
  if gatewayproc.poll() is not None:raise RuntimeError('Gateway exited; inspect new ingress log; no automatic restart')
  try:
   with urlopen('http://127.0.0.1:18132/health',timeout=2) as r:
    if r.status==200:break
  except OSError:pass
  time.sleep(.25)
 else:raise RuntimeError('Gateway readiness timeout; evidence retained, no processes signalled')
 tunnelproc=spawn(tunnel,'tunnel');deadline=time.monotonic()+45;public=None
 while time.monotonic()<deadline:
  if tunnelproc.poll() is not None:raise RuntimeError('Tunnel exited; inspect new ingress log; no automatic restart')
  urls=re.findall(r'https://[a-z0-9-]+\.trycloudflare\.com', (output/'tunnel.log').read_text(errors='replace'))
  if urls:public=urls[0]+'/v1';break
  time.sleep(.5)
 if public is None:raise RuntimeError('Tunnel URL timeout; evidence retained, no processes signalled')
 # GET models verifies transport/model identity and never submits a completion.
 key=json.loads(AUTH.read_text())['model_gateway_key']
 with urlopen(Request(public+'/models',headers={'Authorization':'Bearer '+key}),timeout=25) as r:models=json.load(r)
 if 'deepseek-v4-flash' not in {x['id'] for x in models['data']}:raise RuntimeError('Public model identity differs')
 endpoint={'model_url':public,'service':snapshot,'gateway_port':18132,'upstream_port':18131,'credentials_stored':False}
 dump(output/'endpoint.json',endpoint)
 print(json.dumps({'ready':True,'endpoint_file':str(output/'endpoint.json'),'model_url':public,'gateway_pid':gatewayproc.pid,'tunnel_pid':tunnelproc.pid},indent=2))
if __name__=='__main__':
 try:main()
 except Exception as e:raise SystemExit(type(e).__name__+': '+str(e))

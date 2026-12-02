from pathlib import Path
import os,subprocess,json,hashlib,datetime,sys
R=Path(__file__).resolve().parents[1];P=R/'runtime/patches/c64_p2p_collectives'
assert len(sys.argv)==2;run=sys.argv[1]
assert run.startswith('p2p-collectives-gate-') and '/' not in run
assert not subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'authorized GPUs occupied'
O=R/'results'/run;O.mkdir();C=O/'cache';C.mkdir()
env={k:v for k,v in os.environ.items() if not k.startswith(('TASK3_','TASK4_','VLLM_','NCCL_')) and k!='PYTHONPATH' and not any(t in k.upper() for t in ['SECRET','TOKEN','API_KEY','AUTHORIZATION'])}
env.update(CUDA_VISIBLE_DEVICES='0,1,2,3',NCCL_PROTO='Simple',NCCL_MIN_NCHANNELS='8',NCCL_MAX_NCHANNELS='8',PYTHONDONTWRITEBYTECODE='1',TRITON_CACHE_DIR=str(C/'triton'),CUDA_CACHE_PATH=str(C/'cuda'),XDG_CACHE_HOME=str(C/'xdg'),VLLM_CACHE_ROOT=str(C/'vllm'),VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1',OMP_NUM_THREADS='2',CPATH='/home/zoujiarui/aiinfra/task4/runtime/builddeps/python-headers/usr/include/python3.12:/home/zoujiarui/aiinfra/task4/runtime/builddeps/python-headers/usr/include')
cmd=['/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python','-B','-m','torch.distributed.run','--standalone','--nproc_per_node=4',str(P/'gate.py'),run]
with (O/'controller.log').open('xb',buffering=0) as f:c=subprocess.Popen(cmd,cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
rec={'pid':c.pid,'pgid':c.pid,'argv':cmd,'physical_gpus':[0,1,2,3],'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'sources':{x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in P.glob('*.py')}}
(O/'launch.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)

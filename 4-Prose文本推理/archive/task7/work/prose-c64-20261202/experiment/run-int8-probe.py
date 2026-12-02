from experiment import *
assert (BASE/'ep4-fp8-moe-r1/extended-quality.json').exists()
wait_idle();pid=int((W/'service.pid').read_text());proc=Path('/proc')/str(pid)
assert b'vllm' in (proc/'cmdline').read_bytes() and b'GPU-4999a43b-76ae-f9dd-a4c5-beb59c73ed85' in (proc/'environ').read_bytes()
os.kill(pid,signal.SIGTERM)
for _ in range(90):
 values=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
 if all(int(v)<1000 for v in values.splitlines()):break
 time.sleep(1)
else:raise RuntimeError('ready-tail teardown incomplete')
r=BASE/'int8-communication-r1';r.mkdir(exist_ok=False)
env=os.environ.copy()
for k in list(env):
 if k.startswith(('PROSE_','VLLM_','NCCL_','DG_','B12X_','FLASHINFER_')) or k=='PYTHONPATH':env.pop(k)
env.update({'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':'GPU-4999a43b-76ae-f9dd-a4c5-beb59c73ed85,GPU-13b8329c-f202-f858-89cd-98c45b7a0fb7,GPU-90c256c7-017e-4b11-e7fc-cb7ef3426c72,GPU-ea6d22e5-3f7d-47f0-93bc-293adb57afc7','CUDA_HOME':'/usr/local/cuda','OMP_NUM_THREADS':'1','NCCL_PROTO':'Simple','NCCL_MIN_NCHANNELS':'16','NCCL_MAX_NCHANNELS':'16','PYTHONDONTWRITEBYTECODE':'1'})
env['PATH']=str(P/'runtime/vllm-0.34.0-managed/bin')+':/usr/local/cuda/bin:'+env['PATH']
args=[str(P/'runtime/vllm-0.34.0-managed/bin/torchrun'),'--standalone','--nproc-per-node=4',str(W/'fp8-communication/probe_int8.py'),'--out',str(r/'result.json')]
f=subprocess.Popen(args,cwd=W/'fp8-communication',env=env,stdout=(r/'probe.log').open('ab',buffering=0),stderr=subprocess.STDOUT,start_new_session=True)
(r/'probe.pid').write_text(str(f.pid));print('FP8_PROBE_STARTED',f.pid,flush=True)
try:rc=f.wait(timeout=240)
except subprocess.TimeoutExpired:
 os.killpg(f.pid,signal.SIGTERM);rc=-15
save(r/'exit.json',{'returncode':rc,'time':time.time()})
if rc:raise RuntimeError('FP8 component rejected; original logs retained')
print('FP8_PROBE_COMPLETED',flush=True)

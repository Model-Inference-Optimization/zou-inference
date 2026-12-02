from pathlib import Path
import subprocess,urllib.request,json,time,sys,traceback
r=Path('/home/zoujiarui/aiinfra/task3')
p=r/'runtime/patches/splitk_vector_20261116'
expected=1916115
try:
 for n in range(240):
  assert Path(f'/proc/{expected}').exists(),'expected service exited'
  assert int((r/'results/service-runs/current/pid').read_text())==expected
  try:
   if urllib.request.urlopen('http://127.0.0.1:8001/health',timeout=3).status==200:break
  except Exception:pass
  time.sleep(3)
 else:raise TimeoutError('health readiness timeout')
 metrics=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=10).read().decode()
 idle=[l for l in metrics.splitlines() if l.startswith('vllm:num_requests_running{') or l.startswith('vllm:num_requests_waiting{')]
 assert len(idle)==8 and all(float(l.rsplit(' ',1)[-1])==0 for l in idle),idle
 previous={x.name for x in (r/'results').iterdir()}
 cmd=[str(r/'runtime/venvs/vllm-nightly-be47189f3/bin/python'),'-u',
 str(r/'scripts/benchmark_c128_pipeline_status.py'),
 '--dp-size','4','--warmup-workers','4','--branch-offset','1200',
 '--decode-warmup-tokens','32','--reload-gate',
 '--reference-manifest',str(r/'results/20261115T150822Z-f37ad671/workload-manifest.json')]
 print('BENCH_START',time.time(),flush=True)
 (p/'formal-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
 child=subprocess.Popen(cmd,cwd=r,stdin=subprocess.DEVNULL,stdout=sys.stdout,stderr=subprocess.STDOUT)
 (p/'benchmark.pid').write_text(str(child.pid)+'\n')
 rc=child.wait()
 runs=[x for x in (r/'results').iterdir() if x.name not in previous and (x/'run-config.json').exists()]
 info={'returncode':rc,'ended_epoch':time.time(),'runs':[str(x) for x in runs]}
 print('BENCH_END',json.dumps(info),flush=True)
 for run in runs:
  if not (run/'summary.json').exists():continue
  audit=['python3',str(r/'scripts/audit_fixed_c128_result.py'),str(run),'--reference',str(r/'results/20261115T150822Z-f37ad671'),'--output',str(run/'fixed-contract-audit.json')]
  ar=subprocess.run(audit,cwd=r,stdout=sys.stdout,stderr=subprocess.STDOUT)
  print('AUDIT_EXIT',run,ar.returncode,flush=True)
  print('SUMMARY', (run/'summary.json').read_text(),flush=True)
  info.setdefault('audits',[]).append({'run':str(run),'exit_code':ar.returncode})
 (p/'formal-exit.json').write_text(json.dumps(info,indent=2)+'\n')
except BaseException:
 (p/'formal-controller-error.txt').write_text(traceback.format_exc())
 raise

from pathlib import Path
import subprocess,os,json,hashlib
r=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127');out=r/'results/fc1-layout-screen-001';mod=r/'runtime/patches/c64_fc1_schedule'
manifest=json.loads((mod/'manifest.json').read_text());results=[]
for v in ['compact_a','paired_compact_a','paired_compact_a_cta3']:
 target=out/v
 cmd=['/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/python','-B',str(mod/'gate_gpu.py'),'--run-gpu','--gpu','0','--results',str(target),'--variant',v,'--source-m','16','64','128','--iterations','12','--rounds','9']
 with (out/(v+'.log')).open('x') as f:p=subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,env=os.environ.copy(),cwd=r)
 row={'variant':v,'exit_code':p.returncode}
 if (target/'summary.json').exists():row['summary']=json.loads((target/'summary.json').read_text())
 results.append(row);(out/'screen.json').write_text(json.dumps({'results':results,'scope':'FC1operatoronly','GPU':0},indent=2));print(json.dumps({'variant':v,'exit_code':p.returncode,'timings':row.get('summary',{}).get('timings')}),flush=True)
 text=(out/(v+'.log')).read_text(errors='replace')
 if any(x in text for x in ['illegal memory access','device-side assert']):raise SystemExit('CUDAfault; no further variants')
print('FC1 SCREEN FINISHED',flush=True)

"""Run all isolated FC1 choices serially after task4 GPUs become free."""
from pathlib import Path
import argparse,datetime,hashlib,json,os,subprocess,sys
ROOT=Path(__file__).resolve().parent
TASK4=ROOT.parents[2]
def main():
 p=argparse.ArgumentParser();p.add_argument('--execute',action='store_true');p.add_argument('--gpu',type=int,choices=range(4,8),required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if not a.execute or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(a.gpu):raise SystemExit('Explicit execution and matching allowed GPU required')
 if a.output.exists()or not a.output.resolve().is_relative_to(TASK4/'results'):raise SystemExit('Fresh task4/results directory required')
 busy=subprocess.check_output(['nvidia-smi','-i','4,5,6,7','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
 if busy:raise SystemExit('GPU allocation occupied; no work launched')
 a.output.mkdir(parents=True)
 env=os.environ.copy();env['TASK4_RUNTIME']='0';env['PYTHONDONTWRITEBYTECODE']='1'
 cache=TASK4/'runtime/cache/fc1-matrixload-v2-screen'
 for key,name in [('XDG_CACHE_HOME','xdg'),('CUDA_CACHE_PATH','cuda'),('TRITON_CACHE_DIR','triton'),('TMPDIR','tmp'),('TORCH_EXTENSIONS_DIR','extensions')]:
  q=cache/name;q.mkdir(parents=True,exist_ok=True);env[key]=str(q)
 env['PYTHONPATH']=str(ROOT.parent)
 manifest=json.loads((ROOT/'manifest.json').read_text())
 rec={'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu':a.gpu,'results':[],'performance_scope':'FC1 operator only; full-model gate and benchmark pending'}
 for name in manifest['variants']:
  variant=Path(name).stem;out=a.output/variant
  cmd=[sys.executable,str(ROOT/'gate_gpu.py'),'--run-gpu','--gpu',str(a.gpu),'--results',str(out),'--variant',variant,'--source-m','16','64','128','--iterations','12','--rounds','9']
  with (a.output/(variant+'.log')).open('x')as log:
   result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
  item={'variant':variant,'exit_code':result.returncode,'log':str(a.output/(variant+'.log'))}
  if (out/'summary.json').exists():item['summary']=json.loads((out/'summary.json').read_text())
  rec['results'].append(item);(a.output/'screen.json').write_text(json.dumps(rec,indent=2)+'\n')
  print(json.dumps({'variant':variant,'exit_code':result.returncode,'timings':item.get('summary',{}).get('timings')}),flush=True)
  # A CUDA device fault must not be hidden by continuing with another variant.
  text=(a.output/(variant+'.log')).read_text(errors='replace')
  if any(t in text for t in ['illegal memory access','device-side assert']):raise SystemExit('CUDA fault; stop screen')
 rec['overall_status']='failed' if any(x['exit_code']!=0 for x in rec['results']) else 'all_operator_gates_passed'
 (a.output/'screen.json').write_text(json.dumps(rec,indent=2)+'\n')
 if rec['overall_status']=='failed':raise SystemExit(1)
if __name__=='__main__':main()

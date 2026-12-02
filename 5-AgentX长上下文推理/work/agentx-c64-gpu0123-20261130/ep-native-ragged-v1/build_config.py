"""Exact nativeDBO V5 + source-pinned ragged child; default CPU config only."""
import argparse,importlib.util,json
from pathlib import Path
from raggeddbo.contracts import PARENT,PACKAGE,sha,require

def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt):
 sp=importlib.util.spec_from_file_location('_ragged_native_dbo_build',PARENT/'build_config.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
 cfg=m.build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt)
 argv=cfg['argv'];env=cfg['environment'];i=argv.index('--worker-extension-cls')+1
 require(argv[i]=='nativedbo.worker.NativeDBOWorker'and env.get('VLLM_DBO_COMM_SMS')=='0','Exact parent DBO and physical SM contract')
 argv[i]='raggeddbo.worker.RaggedDBOWorker';argv[1]=str(PACKAGE/'entry.py');env['PYTHONPATH']=str(PACKAGE)+':'+env['PYTHONPATH']
 env.update(TASK4_NATIVE_RAGGED='1',TASK4_NATIVE_RAGGED_SHA256=sha(PACKAGE/'manifest.json'))
 cfg['provenance']['native_ragged']=dict(real_perlane_EP_counts=True,pure_decode_max_rows=192,min_local_rows=2,full_native_alignment=True,no_interrank_padding=True,additional_collectives=0,formal_eligible=False)
 return cfg
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--prefill-gate',type=Path,required=True);p.add_argument('--decode-gate',type=Path,required=True);p.add_argument('--fc1-gate',type=Path,required=True);p.add_argument('--admission-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt),f,indent=2)

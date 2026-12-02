"""One prefill callback child on exact ragged+tiled decode ancestry."""
import argparse,json,sys
from pathlib import Path
from prefilltiled.contracts import PARENT,PACKAGE,WORKER,load,sha,require,composition_receipt

def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,tiled_gate,composition_gate):
 gate=composition_receipt(composition_gate)
 prior=list(sys.path)
 try:
  sys.path.insert(0,str(PARENT))
  parent=load('_prefill_exact_combined_build',PARENT/'build_config.py');cfg=parent.build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,tiled_gate)
 finally:sys.path[:]=prior
 a=cfg['argv'];e=cfg['environment'];i=a.index('--worker-extension-cls')+1
 require(a[i]=='raggedtiled.worker.RaggedTiledWorker'and e.get('VLLM_DBO_COMM_SMS')=='0','Exact parent/physicalSM contract')
 a[i]=WORKER;a[1]=str(PACKAGE/'entry.py');e['PYTHONPATH']=str(PACKAGE)+':'+e['PYTHONPATH']
 e.update(TASK4_PREFILL_TILED='1',TASK4_PREFILL_TILED_SHA256=sha(PACKAGE/'manifest.json'),TASK4_PREFILL_TILED_GATE=gate['path'],TASK4_PREFILL_TILED_GATE_SHA256=gate['sha256'])
 cfg['provenance']['prefill_tiled']=dict(gate=gate,native_prefill_called_once=True,decode_callback_retained=True,flat_count_arena=True,private_preallocated_streams=8,max_width=65536,dynamic_device_ends=True,formal_eligible=False)
 return cfg
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
 for name in('prefill-gate','decode-gate','fc1-gate','admission-receipt','tiled-gate','composition-gate','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt,a.tiled_gate,a.composition_gate),f,indent=2)

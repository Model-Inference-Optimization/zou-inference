"""NativeDBOv5 knobs unchanged; one explicit original nativePV factory child."""
import argparse,json
from pathlib import Path
from pvchild.contracts import PARENT,PACKAGE,WORKER,GATE,PATCH,sha,load,require,receipt

def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt):
 gate=receipt();parent=load('_pv_native_builder',PARENT/'build_config.py');cfg=parent.build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt)
 a=cfg['argv'];e=cfg['environment'];i=a.index('--worker-extension-cls')+1
 require(a[i]=='nativedbo.worker.NativeDBOWorker'and e.get('VLLM_DBO_COMM_SMS')=='0','Exact nativeV5 identity/zeroSM')
 a[i]=WORKER;a[1]=str(PACKAGE/'entry.py');e['PYTHONPATH']=str(PACKAGE)+':'+str(PATCH.parent)+':'+e['PYTHONPATH']
 e.update(TASK4_NATIVE_PV='1',TASK4_NATIVE_PV_SHA256=sha(PACKAGE/'manifest.json'),TASK4_ATTENTION_NATIVE_LOAD='1',TASK4_ATTENTION_NATIVE_GATE=str(GATE))
 cfg['provenance']['native_pv']=dict(original_gate=gate,original_loader=True,stable_selectors_EP_MoE_unchanged=True,model_qualified=False,formal_eligible=False)
 return cfg
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
 for flag in('prefill-gate','decode-gate','fc1-gate','admission-receipt','output'):p.add_argument('--'+flag,type=Path,required=True)
 a=p.parse_args()
 with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt),f,indent=2)

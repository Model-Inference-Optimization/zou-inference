"""Exact prefillV3 settings, fresh worker/entry and ragged optin removed."""
import argparse,json
from pathlib import Path
from raggedoff.contracts import PACKAGE,WORKER,sha,parent_builder,require
def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,tiled_gate,composition_gate):
 cfg=parent_builder().build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,tiled_gate,composition_gate)
 a=cfg['argv'];e=cfg['environment'];i=a.index('--worker-extension-cls')+1
 require(a[i]=='prefilltiled.worker.PrefillTiledWorker'and e.get('VLLM_DBO_COMM_SMS')=='0'and e.get('TASK4_MOE_STREAMS')=='1','Exact native prefill parent/SM/MoE settings')
 require(not any(k in e for k in('TASK4_NATIVE_PV','TASK4_ATTENTION_NATIVE_LOAD','TASK4_PACKET_DBO')),'PV-OFF/packet-OFF ablation')
 a[i]=WORKER;a[1]=str(PACKAGE/'entry.py');e['PYTHONPATH']=str(PACKAGE)+':'+e['PYTHONPATH']
 e.pop('TASK4_NATIVE_RAGGED',None);e.pop('TASK4_NATIVE_RAGGED_SHA256',None)
 e.update(TASK4_PREFILL_NO_RAGGED='1',TASK4_PREFILL_NO_RAGGED_SHA256=sha(PACKAGE/'manifest.json'))
 cfg['provenance']['prefill_no_ragged']=dict(ragged=False,removed_call_only='self._ragged=ragged.install(self)',native_DBO_unchanged=True,native_zeroquery_unchanged=True,tiled_prefill=True,tiled_decode=True,MoE_streams_parent_retained=True,nativePV=False,packet=False,model_qualified=False,formal_eligible=False)
 return cfg
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True)
 for name in('prefill-gate','decode-gate','fc1-gate','admission-receipt','tiled-gate','composition-gate','output'):p.add_argument('--'+name,type=Path,required=True)
 a=p.parse_args()
 with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt,a.tiled_gate,a.composition_gate),f,indent=2)

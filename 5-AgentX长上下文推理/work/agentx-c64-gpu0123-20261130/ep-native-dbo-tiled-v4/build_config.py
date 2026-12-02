"""Exact nativeDBO candidate + passed tiledV2 decode child; no lifecycle."""
import argparse,importlib.util,json,sys
from pathlib import Path
from tileddecode.contracts import PARENT,PACKAGE,PRIMITIVE,verify,receipt,sha,require


def load(name,path):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m


def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,tiled_gate):
    gate=receipt(tiled_gate)
    parent=load('_tiled_original_native_dbo_build',PARENT/'build_config.py');cfg=parent.build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt)
    argv=cfg['argv'];env=cfg['environment'];i=argv.index('--worker-extension-cls')+1
    require(env.get('VLLM_DBO_COMM_SMS')=='0','Exact parent zero-SM-reservation paged-MQA contract')
    require(argv[i]=='nativedbo.worker.NativeDBOWorker','ExactnativeDBOparent')
    argv[i]='tileddecode.worker.TiledDecodeWorker';argv[1]=str(PACKAGE/'entry.py');env['PYTHONPATH']=str(PACKAGE)+':'+env['PYTHONPATH']
    env.update(TASK4_TILED_DECODE='1',TASK4_TILED_DECODE_SHA256=sha(PACKAGE/'manifest.json'),TASK4_TILED_DECODE_GATE=gate['path'],TASK4_TILED_DECODE_GATE_SHA256=gate['sha256'])
    cfg['provenance']['tiled_decode']=dict(gate=gate,prefill_parent_unchanged=True,fullwidth=81920,private_preallocated_streams=8,native_called_once=True,allocation_hotpath=False,formal_eligible=False)
    return cfg


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--prefill-gate',type=Path,required=True);p.add_argument('--decode-gate',type=Path,required=True);p.add_argument('--fc1-gate',type=Path,required=True);p.add_argument('--admission-receipt',type=Path,required=True);p.add_argument('--tiled-gate',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt,a.tiled_gate),f,indent=2)

"""CPU-only exact child config of corrected deterministic DBO parent config."""
from hashlib import sha256
import argparse,copy,json,os,re
from pathlib import Path

W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
PACKAGE=W/'ep-moe-stream-v1'


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def build(parent_config,parent_config_sha,parent_package,parent_manifest_sha,admission_receipt,admission_sha,parent_contract):
    parent_config=Path(parent_config);parent_package=Path(parent_package);admission_receipt=Path(admission_receipt)
    if sha(parent_config)!=parent_config_sha or sha(parent_package/'manifest.json')!=parent_manifest_sha:raise RuntimeError('Actual corrected DBO parent config/package pins required')
    for name,want in json.loads((parent_package/'manifest.json').read_text())['files'].items():
        if sha(parent_package/name)!=want:raise RuntimeError('Parent source drift '+name)
    if sha(admission_receipt)!=admission_sha:raise RuntimeError('Actual admission receipt pin required')
    cfg=copy.deepcopy(json.loads(parent_config.read_text()));argv=cfg['argv'];env=cfg['environment']
    if '--enable-dbo'not in argv or '--enable-expert-parallel'not in argv or env.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('Parent must already be corrected physical0123 EP DBO config')
    if not parent_contract.get('deterministic_native_ep')or not parent_contract.get('receiver_waits_preserved'):raise RuntimeError('Actual parent compatibility declaration required')
    idx=argv.index('--worker-extension-cls')+1;worker=argv[idx]
    if worker=='moestream.worker.MoEStreamWorker':raise RuntimeError('Fresh parent config only')
    if '--num-ubatches'in argv and argv[argv.index('--num-ubatches')+1]!='2':raise RuntimeError('Exact two-ubatch parent only')
    parent=dict(package=str(parent_package),manifest_sha256=parent_manifest_sha,worker=worker,config_path=str(parent_config),config_sha256=parent_config_sha)
    argv[idx]='moestream.worker.MoEStreamWorker'
    env['PYTHONPATH']=str(PACKAGE)+':'+env['PYTHONPATH']
    env.update(TASK4_MOE_STREAMS='1',TASK4_MOE_STREAMS_SHA256=sha(PACKAGE/'manifest.json'),TASK4_MOE_PARENT=json.dumps(parent),TASK4_MOE_PARENT_CONTRACT=json.dumps(parent_contract),TASK4_MOE_ADMISSION_RECEIPT=str(admission_receipt),TASK4_MOE_ADMISSION_SHA256=admission_sha)
    cfg['provenance']['moe_streams']=dict(parent=parent,admission=dict(path=str(admission_receipt),sha256=admission_sha),formal_eligible=False,numerical_thresholds_unchanged=True,eager_only=True,cap160_phase376=True)
    return cfg


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent-config',type=Path,required=True);p.add_argument('--parent-config-sha',required=True);p.add_argument('--parent-package',type=Path,required=True);p.add_argument('--parent-manifest-sha',required=True);p.add_argument('--admission-receipt',type=Path,required=True);p.add_argument('--admission-sha',required=True);p.add_argument('--parent-contract',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cfg=build(a.parent_config,a.parent_config_sha,a.parent_package,a.parent_manifest_sha,a.admission_receipt,a.admission_sha,json.loads(a.parent_contract.read_text()))
    with a.output.open('x')as f:json.dump(cfg,f,indent=2);f.write('\n')

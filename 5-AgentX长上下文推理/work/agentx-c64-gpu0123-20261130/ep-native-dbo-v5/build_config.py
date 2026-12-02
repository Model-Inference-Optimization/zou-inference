"""Fresh exact nativeDBO config; source/receipts only, no launcher."""
import argparse,importlib.util,json,os,sys
from pathlib import Path
from hashlib import sha256

W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130');PACKAGE=W/'ep-native-dbo-v5';PARENT=W/'ep-stable-decode-v1'


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt):
    saved=sys.modules.get('decode_contracts');prior=list(sys.path)
    try:
        sys.path.insert(0,str(PARENT));sp=importlib.util.spec_from_file_location('decode_contracts',PARENT/'decode_contracts.py');h=importlib.util.module_from_spec(sp);sys.modules['decode_contracts']=h;sp.loader.exec_module(h)
        sp=importlib.util.spec_from_file_location('_native_dbo_original_build',PARENT/'build_config.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);cfg=m.build(run,prefill_gate,decode_gate)
    finally:
        sys.path[:]=prior
        if saved is None:sys.modules.pop('decode_contracts',None)
        else:sys.modules['decode_contracts']=saved
    argv=cfg['argv'];env=cfg['environment'];i=argv.index('--worker-extension-cls')+1
    if argv[i]!='worker.StableDecodeWorker':raise RuntimeError('Exactstabledecode original config')
    argv[1]=str(PACKAGE/'entry.py')
    argv[i]='nativedbo.worker.NativeDBOWorker';argv+=['--enable-dbo','--dbo-decode-token-threshold','256','--dbo-prefill-token-threshold','256']
    # Leave room for actual two-lane complete deterministic route/intermediate
    # workspace growth and record new profile; never alter weights/KV math.
    argv[argv.index('--gpu-memory-utilization')+1]='0.82'
    env['PYTHONPATH']=':'.join(map(str,[PACKAGE,W/'ep-native-deterministic-v2',W/'ep-moe-stream-v1',W/'ep-deterministic-regquant-v1']))+':'+env['PYTHONPATH']
    env.update(VLLM_DBO_COMM_SMS='0',TASK4_NATIVE_DBO_CONFIG_COMPAT='1',TASK4_NATIVE_DBO='1',TASK4_NATIVE_DBO_SHA256=sha(PACKAGE/'manifest.json'),TASK4_EP_DIAG_REGQUANT='1',TASK4_EP_DIAG_FC1_GATE=str(fc1_gate),TASK4_MOE_STREAMS='1',TASK4_MOE_STREAMS_SHA256=sha(W/'ep-moe-stream-v1/manifest.json'),TASK4_MOE_ADMISSION_RECEIPT=str(admission_receipt),TASK4_MOE_ADMISSION_SHA256=sha(admission_receipt))
    cfg['provenance']['native_dbo']=dict(fresh_worker=True,DBO=2,threshold=256,native_deterministic_EP=True,async_BF16_AgRs=True,packet_Fp8=False,aligned_positions_slots=True,zeroquery=True,private_selector_streams=8,registerFC1_gate=str(fc1_gate),admission_receipt=str(admission_receipt),memory_profile_new=True,numerical_limits=dict(relative_l2_max=.03,cosine_min=.999),formal_eligible=False)
    return cfg


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-id',required=True);p.add_argument('--prefill-gate',type=Path,required=True);p.add_argument('--decode-gate',type=Path,required=True);p.add_argument('--fc1-gate',type=Path,required=True);p.add_argument('--admission-receipt',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt),f,indent=2)

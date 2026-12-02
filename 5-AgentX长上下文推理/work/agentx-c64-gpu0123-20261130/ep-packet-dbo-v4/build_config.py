"""Fresh packet/sourceFP8 deterministic nativeDBO child, exact parent config."""
import argparse,importlib.util,json,sys
from pathlib import Path
from hashlib import sha256
W=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')
PACKAGE=W/'ep-packet-dbo-v4';PARENT=W/'ep-native-dbo-v5'

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt,packet_gate):
    sp=importlib.util.spec_from_file_location('_packet_dbo_parent_builder',PARENT/'build_config.py')
    m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    cfg=m.build(run,prefill_gate,decode_gate,fc1_gate,admission_receipt)
    argv=cfg['argv'];env=cfg['environment'];i=argv.index('--worker-extension-cls')+1
    if env.get('VLLM_DBO_COMM_SMS')!='0':raise RuntimeError('Full SM schedule metadata and DeepGEMM launch agreement')
    if argv[i]!='nativedbo.worker.NativeDBOWorker':raise RuntimeError('ExactnativeDBOv5 parent builder')
    argv[i]='packetdbo.worker.PacketDBOWorker'
    argv[1]=str(PACKAGE/'entry.py')
    env['PYTHONPATH']=str(PACKAGE)+':'+env['PYTHONPATH']
    paths=env['PYTHONPATH'].split(':')
    if paths.index(str(W/'ep-native-deterministic-v2'))>paths.index(str(W/'ep-deterministic-regquant-v1')):
        raise RuntimeError('NativeEPworkspace provider must precede hybrid epdiag package')
    env.update(TASK4_PACKET_DBO_CONFIG_COMPAT='1',TASK4_PACKET_DBO='1',TASK4_PACKET_DBO_SHA256=sha(PACKAGE/'manifest.json'),TASK4_PACKET_OPERATOR_GATE=str(packet_gate))
    # Packet frontends have independent runtime proof. Keep first service on
    # native DBO compute stream; old frontend-cap receipt does not qualify packet.
    for key in('TASK4_NATIVE_DBO_CONFIG_COMPAT','TASK4_NATIVE_DBO','TASK4_NATIVE_DBO_SHA256','TASK4_MOE_STREAMS','TASK4_MOE_STREAMS_SHA256','TASK4_MOE_ADMISSION_RECEIPT','TASK4_MOE_ADMISSION_SHA256'):
        env.pop(key,None)
    env['TASK4_PACKET_PARENT_ADMISSION_RECEIPT']=str(admission_receipt)
    cfg['provenance']['packet_dbo']=dict(fresh_worker=True,packet_rows=[128,192,256,384,512],sourceFP8_remaining_dynamic=True,nativeBF16_semantic_fallback=True,native_deterministic_fullroute=True,asyncBF16_finalize_unchanged=True,moe_stream_overlay=False,packet_operator_gate=str(packet_gate),packet_operator_gate_sha256=sha(packet_gate),formal_eligible=False)
    return cfg

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-id',required=True)
    for name in('prefill-gate','decode-gate','fc1-gate','admission-receipt','packet-gate','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    with a.output.open('x')as f:json.dump(build(a.run_id,a.prefill_gate,a.decode_gate,a.fc1_gate,a.admission_receipt,a.packet_gate),f,indent=2)

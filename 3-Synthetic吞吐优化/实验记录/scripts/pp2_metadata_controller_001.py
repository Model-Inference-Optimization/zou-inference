"""Root-run readiness and all-DP metadata collection; no model request."""
from pp2_native_common_001 import *
import argparse,datetime

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='startup-001');parser.add_argument('--timeout',type=int,default=1800);args=parser.parse_args();tag=label(args.label)
    directory=ROOT/'results'/RUN;owned=identity()
    assert not any(path.exists() for path in metadata_files(tag)),'metadata label already used; select a new label'
    deadline=time.monotonic()+args.timeout
    while time.monotonic()<deadline:
        assert Path('/proc',str(owned['launch']['pid'])).exists(),'owned API process exited'
        text=(directory/'service.log').read_text(errors='replace')
        assert 'Engine core initialization failed' not in text and 'Traceback (most recent call last)' not in text,'startup failure retained in service.log'
        try:call('/health',timeout=3);break
        except OSError:time.sleep(3)
    else:raise RuntimeError('PP2 readiness deadline')
    before=wait_idle();(directory/('metadata-'+tag+'-idle-before.txt')).write_text(before)
    response=call('/collective_rpc',{'method':'pp_native_metadata','args':[tag],'kwargs':{},'timeout':120},timeout=150)
    with (directory/('metadata-'+tag+'-rpc.json')).open('x') as stream:json.dump(response,stream,indent=2)
    deadline=time.monotonic()+30
    while not all(path.exists() for path in metadata_files(tag)) and time.monotonic()<deadline:time.sleep(.2)
    rows=qualify_metadata(tag)
    logtext=(directory/'service.log').read_text(errors='replace')
    memory_lines=[line for line in logtext.splitlines() if any(x in line for x in ('Model loading took','Available KV cache memory:','Memory after warmup:','GPU KV cache size:','Graph capturing finished'))]
    result={'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'metadata_passed':True,'label':tag,'service_identity':owned,'script_sha256':sha(Path(__file__)),'rows':rows,'startup_memory_log_lines':memory_lines,'RPC_return_may_show_only_DP0':True,'saved_DP_PP_files_authoritative':True,'model_quality_established':False}
    with (directory/('metadata-'+tag+'-summary.json')).open('x') as stream:json.dump(result,stream,indent=2)
    print(json.dumps(result),flush=True)
if __name__=='__main__':main()

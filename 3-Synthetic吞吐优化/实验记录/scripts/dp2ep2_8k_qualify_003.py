"""Root-run true-replica metadata gate and saved74request API smoke."""
from pathlib import Path
import argparse,concurrent.futures,hashlib,json,math,os,re,time,urllib.request,subprocess
ROOT=Path(__file__).resolve().parents[1];RUN='true-replicas-dp2ep2-8k-002';OUT=ROOT/'results'/RUN

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def load(path):return json.loads(path.read_text())
def call(port,path,body=None,replica=None,timeout=600):
    headers={'Content-Type':'application/json'}
    if replica is not None:headers['X-PP2-Replica']=str(replica)
    req=urllib.request.Request(f'http://127.0.0.1:{port}'+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=timeout) as stream:
        raw=stream.read();return json.loads(raw) if raw else {}
def idle_once(port):
    with urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics',timeout=10) as stream:text=stream.read().decode()
    rows=[x for x in text.splitlines() if x.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
    assert len(rows)==(8 if port==18011 else 4) and all(float(x.split()[-1])==0 for x in rows),(port,rows)
    return text
def idle(port):
    deadline=time.monotonic()+180
    while True:
        try:return idle_once(port)
        except AssertionError:
            if time.monotonic()>=deadline:raise
            time.sleep(.5)
def identity():
    launch=load(OUT/'launch.json');assert launch['run']==RUN and launch['config_sha256']==sha(ROOT/'configs'/(RUN+'.json'))
    for row in launch['children']:
        assert os.getpgid(row['pid'])==row['pgid']==row['pid']
        cmd=[x.decode() for x in Path('/proc',str(row['pid']),'cmdline').read_bytes().split(b'\0') if x];assert cmd==row['argv']
    return launch

def main():
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['metadata','canary']);parser.add_argument('--label',default=None);parser.add_argument('--metadata-label',default='startup-001');args=parser.parse_args();tag=args.label or ('startup-001' if args.action=='metadata' else 'canary-001');assert re.fullmatch('[A-Za-z0-9_-]+',tag)
    launch=identity()
    if args.action=='metadata':
        deadline=time.monotonic()+1800
        while time.monotonic()<deadline:
            try:call(18011,'/health',timeout=3);break
            except OSError:time.sleep(3)
        else:raise RuntimeError('bothreplicasnothealthybeforedeadline')
        records=[]
        for index in range(2):
            idle(18021+index);folder=OUT/f'replica{index}'/('metadata-'+tag);assert not folder.exists(),'selectfreshmetadatalabel'
            response=call(18021+index,'/collective_rpc',{'method':'true_replica_metadata','args':[tag],'kwargs':{},'timeout':120},timeout=150)
            with (OUT/f'replica{index}'/('metadata-'+tag+'-rpc.json')).open('x') as f:json.dump(response,f,indent=2)
            for pp in range(2):
                path=folder/f'pp{pp}.json';record=load(path)
                assert record['physical_gpu']==index*2+pp and record['pp_rank']==pp and record['replica']==index
                assert record['configured']=={'pp':2,'dp':1,'tp':1,'EP':False}
                assert record['available_KV_bytes']>=6*1024**3 and record['graphs']['captured']
                backends=record['target']['backends'];assert backends and all(x['parallel']=={'tp_size':1,'dp_size':1,'ep_size':1,'use_ep':False} and x['quant_mode']=='w4a8_mx' for x in backends)
                assert (record['draft'] is not None)==(pp==1)
                records.append({'path':str(path),'sha256':sha(path),'replica':index,'pp':pp,'loadedGiB':record['loaded_model_bytes']/1024**3,'KVGiB':record['available_KV_bytes']/1024**3,'effective_MoE_TP':1,'pid':record['pid']})
        gpu_rows=subprocess.check_output(['nvidia-smi','-i','0,1,2,3','--query-compute-apps=pid','--format=csv,noheader'],text=True).split()
        assert {int(x) for x in gpu_rows}=={row['pid'] for row in records},'GPUworkerownershipdiffersfrommetadata'
        for row in records:
            group=next(x['pgid'] for x in launch['children'] if x['role']==f"replica{row['replica']}")
            assert os.getpgid(row['pid'])==group
        result={'passed':True,'identity':launch,'metadata':records,'actual_two_independent_PP2_DP1_replicas':True,'script_sha256':sha(Path(__file__))}
        with (OUT/('metadata-'+tag+'-summary.json')).open('x') as f:json.dump(result,f,indent=2)
        print(json.dumps(result),flush=True);return
    metadata=load(OUT/('metadata-'+args.metadata_label+'-summary.json'));assert metadata['passed']
    planpath=OUT/'bounded-canary-inputs.json';plan=load(planpath);folder=OUT/tag;folder.mkdir();baseline=ROOT/'results/context-alias-001/mixed-correctness-01'
    assert load(OUT/'bounded-canary-input-diff.json')['original_sha256']==(baseline/'input-sha256.txt').read_text().strip()
    errors=[];comparisons=[];responses={}
    def execute(item,name,port=18011,hint=None):
        body={'model':'deepseek-v4-flash','prompt':item['prompt_ids'],'max_tokens':item['max_tokens'],'temperature':0,'seed':42,'ignore_eos':True,'return_token_ids':True,'cache_salt':RUN+'-'+tag+'-'+name+'-'+str(item['index'])+'-'+str(port)+'-'+str(hint)}
        response=call(port,'/v1/completions',body,hint);choice=response['choices'][0];ids=choice['token_ids'];usage=response['usage']
        assert choice['finish_reason']=='length' and len(ids)==usage['completion_tokens']==item['max_tokens']
        assert usage['prompt_tokens']==len(item['prompt_ids']) and usage['prompt_tokens_details']['cached_tokens']==0
        assert all(type(x) is int and x>=0 for x in ids)
        return response
    # Identical token input directly and throughhintedLB onbothreplicas. No token rewriting.
    first=plan['cases'][0]['requests'][0];direct=[]
    for index in range(2):
        a=execute(first,'paired-short',18021+index);b=execute(first,'paired-short',18011,index)
        direct.append({'replica':index,'direct':a,'proxy':b,'token_ids_equal':a['choices'][0]['token_ids']==b['choices'][0]['token_ids']})
    (folder/'direct-proxy-comparison.json').write_text(json.dumps(direct,indent=2))
    for phase in plan['cases']:
        name=phase['case'];d=folder/name;d.mkdir();idle(18011)
        def one(item):
            try:row={'index':item['index'],'response':execute(item,name),'input_tokens':len(item['prompt_ids'])}
            except Exception as exc:row={'index':item['index'],'error':type(exc).__name__,'message':str(exc)}
            (d/(str(item['index'])+'.json')).write_text(json.dumps(row,indent=2));return row
        with concurrent.futures.ThreadPoolExecutor(len(phase['requests'])) as pool:rows=list(pool.map(one,phase['requests']))
        idle(18021);idle(18022);(d/'metrics-after.txt').write_text(idle(18011));errors.extend(x for x in rows if 'error'in x);responses[name]=rows
        for row in rows:
            ref=baseline/name/(str(row['index'])+'.json')
            if 'response'in row and ref.exists():
                a=row['response']['choices'][0]['token_ids'];b=load(ref)['response']['choices'][0]['token_ids'];comparisons.append({'case':name,'index':row['index'],'equal':a==b,'first_difference':next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None),'baseline':str(ref),'baseline_sha256':sha(ref)})
        print(json.dumps({'case':name,'requests':len(rows),'errors':errors}),flush=True)
        if errors:break
    repeat=None
    if not errors:repeat=responses['short'][0]['response']['choices'][0]['token_ids']==responses['short-after'][0]['response']['choices'][0]['token_ids']
    result={'passed_smoke':not errors,'errors':errors,'requests':sum(len(x) for x in responses.values()),'extra_direct_proxy_requests':4,'repeat_token_ids_equal':repeat,'direct_proxy_each_replica_equal':[x['token_ids_equal'] for x in direct],'baseline_comparisons':comparisons,'input_sha256':sha(planpath),'identity':launch,'script_sha256':sha(Path(__file__)),'formal_benchmark':False,'model_quality_established':False,'actual_graph_dispatch_instrumented':False,'all_requests_through_native_TP_sampling':True}
    (folder/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
    if errors:raise SystemExit(2)
if __name__=='__main__':main()

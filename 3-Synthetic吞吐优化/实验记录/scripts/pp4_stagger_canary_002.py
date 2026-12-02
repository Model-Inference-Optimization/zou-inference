"""Root-run PP4 transition smoke; preparation never sends an API request."""
from pathlib import Path
import argparse,concurrent.futures,datetime,hashlib,json,os,re,threading,time,urllib.request,urllib.error
B=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
RUN='pp4-k4-stagger-002'; BASE='http://127.0.0.1:18011'
def readj(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def call(path,body=None,timeout=600):
    req=urllib.request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=timeout) as f:
        raw=f.read();return json.loads(raw) if raw else {}
def metrics():
    with urllib.request.urlopen(BASE+'/metrics',timeout=10) as f:return f.read().decode()
def wait_idle(timeout=90):
    deadline=time.monotonic()+timeout; last=None
    while time.monotonic()<deadline:
        last=metrics(); lines=[l for l in last.splitlines() if l.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
        assert len(lines)==2,('expected exactly DP1 running/waiting series',lines)
        vals=[float(l.split()[-1]) for l in lines]
        if not any(vals):return last
        time.sleep(.5)
    raise RuntimeError('service did not become idle: '+repr(vals))
def prefix_comparison(a,b):
    n=min(len(a),len(b)); k=next((i for i in range(n) if a[i]!=b[i]),n)
    return {'exact_equal':a==b,'equal_prefix_tokens':k,'compared_tokens':n,'first_mismatch':None if k==n else {'index':k,'current':a[k],'reference':b[k]}}
def metadata(label):
    records=[readj(B/'results'/RUN/('metadata-'+label)/('rank'+str(i)+'.json')) for i in range(4)]
    for rank,r in enumerate(records):
        assert r['pp_rank']==rank and r['tp_rank']==r['dp_rank']==0
        assert r['group_sizes']=={'pp':4,'tp':1,'dp':1,'ep':1},r['group_sizes']
        assert r['max_num_seqs']==64 and r['max_num_batched_tokens']==8576
        assert (r['speculator'] is not None)==(rank==3)
        assert (r['draft'] is not None)==(rank==3)
        assert r['target']['start_layer']==[0,11,22,33][rank]
        assert r['target']['end_layer']==[11,22,33,43][rank]
        assert r['graphs'] is not None and r['graphs']['captured']
    assert records[3]['draft']['num_layers']==3
    assert all(r['workspace_capacity_bytes']==848*1024*1024 for r in records)
    assert all(r['workspace_actual_buffers'] and all(b['bytes']==848*1024*1024 for b in r['workspace_actual_buffers']) for r in records)
    return {'labels':label,'files':[{'path':str(B/'results'/RUN/('metadata-'+label)/('rank'+str(i)+'.json')),'sha256':sha(B/'results'/RUN/('metadata-'+label)/('rank'+str(i)+'.json'))} for i in range(4)],'last_stage_draft':records[3]['draft'],'last_stage_target_aux':records[3]['target']['aux_hidden_layers']}
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--label',default='canary-pp4-001');ap.add_argument('--metadata-label',default='startup-001');a=ap.parse_args()
    assert re.fullmatch('[A-Za-z0-9_-]+',a.label) and re.fullmatch('[A-Za-z0-9_-]+',a.metadata_label)
    out=B/'results'/RUN/a.label;out.mkdir()
    def save(p,x):(out/p).write_text(json.dumps(x,indent=2))
    config=B/'configs'/(''+RUN+'.json'); launch=readj(B/'results'/RUN/'launch.json')
    assert launch['run']==RUN and launch['gpu_ids']==[0,1,2,3] and launch['config_sha256']==sha(config)
    assert Path('/proc/'+str(launch['pid'])+'/cmdline').exists(),'owned API PID missing'
    assert os.getpgid(launch['pid'])==launch['pgid']==launch['pid']
    cmd=Path('/proc/'+str(launch['pid'])+'/cmdline').read_bytes().split(b'\0');cmd=[x.decode() for x in cmd if x]
    assert '--pipeline-parallel-size' in cmd and cmd[cmd.index('--pipeline-parallel-size')+1]=='4'
    assert '--worker-extension-cls' in cmd and cmd[cmd.index('--worker-extension-cls')+1]=='c64_pp_stagger_v2.metadata.PPWorkspaceExtension'
    save('service-identity.json',{'launch':launch,'live_cmdline':cmd,'script_sha256':sha(Path(__file__))})
    deadline=time.monotonic()+1200
    while time.monotonic()<deadline:
        try:call('/health',timeout=3);break
        except OSError:time.sleep(3)
    else:raise RuntimeError('PP4 service not ready')
    save('metadata-qualification.json',metadata(a.metadata_label))
    (out/'metrics-before.txt').write_text(wait_idle())
    logpath=B/'results'/RUN/'service.log';log_offset=logpath.stat().st_size
    phrase='Each item contains an integer value and a linked sequence of dependent keys. '
    def text_prompt(i,reps):return 'Write Python code with tests for problem '+str(i)+'.\n'+phrase*reps
    # Same serial prompt/greedy settings as the earlier native TP4/DP2TP2 canaries.
    short=text_prompt(0,1)
    # Tokenize then send token IDs so C64 input is demonstrably 4,100, with fresh cache salts.
    tok=call('/tokenize',{'model':'deepseek-v4-flash','prompt':text_prompt(0,400)})['tokens']
    assert len(tok)>=4100
    c64_prompt=tok[:4100]
    save('workload.json',{'model':'deepseek-v4-flash','temperature':0,'seed':42,'ignore_eos':True,'cache_salt_prefix':a.label,'c64_input_tokens':4100,'c64_output_tokens':512,'cases':['short','short-repeat','heterogeneous','c64','short-after-c64'],'note':'Variable prompt lengths, output lengths, and staggered C64 admission exercise decode-only and mixed-eligible transitions; this client does not instrument or prove actual graph dispatch.'})
    allrows={};summaries=[]
    def run_case(case,n):
        d=out/case;d.mkdir();barrier=threading.Barrier(n);started=time.monotonic()
        def one(i):
            if case.startswith('short'):prompt=short;length=128;delay=0
            elif case=='heterogeneous':prompt=text_prompt(i,[1,32,150,220][i%4]);length=[32,128,256,512][i%4];delay=(i%4)*.04
            else:prompt=c64_prompt;length=512;delay=(i%8)*.06
            body={'model':'deepseek-v4-flash','prompt':prompt,'max_tokens':length,'temperature':0,'seed':42,'ignore_eos':True,'return_token_ids':True,'cache_salt':a.label+'-'+case+'-'+str(i)}
            if case.startswith('short'):body['logprobs']=1
            row={'index':i,'requested_tokens':length,'delay':delay};barrier.wait();time.sleep(delay)
            try:
                t=time.monotonic();x=call('/v1/completions',body);row['elapsed']=time.monotonic()-t
                choice=x['choices'][0];ids=choice['token_ids'];usage=x['usage']
                assert len(ids)==length and usage['completion_tokens']==length
                assert all(type(t) is int and t>=0 for t in ids)
                assert choice['finish_reason']=='length',choice['finish_reason']
                if case=='c64':assert usage['prompt_tokens']==4100,usage
                details=usage.get('prompt_tokens_details') or {}
                assert not details.get('cached_tokens',0),details
                row['response']=x
            except Exception as e:
                row.update(error=type(e).__name__,message=str(e))
                if isinstance(e,urllib.error.HTTPError):row['body']=e.read().decode()[:5000]
            (d/(str(i)+'.json')).write_text(json.dumps(row,indent=2));return row
        with concurrent.futures.ThreadPoolExecutor(n) as pool:rows=list(pool.map(one,range(n)))
        (d/'metrics-after.txt').write_text(wait_idle())
        errors=[r for r in rows if 'error' in r]
        summary={'case':case,'requests':n,'elapsed':time.monotonic()-started,'errors':errors}
        summaries.append(summary);allrows[case]=rows;save('progress.json',summaries);print(json.dumps(summary),flush=True)
        assert not errors,summary
    for case,n in [('short',1),('short-repeat',1),('heterogeneous',8),('c64',64),('short-after-c64',1)]:run_case(case,n)
    cur=allrows['short'][0]['response']['choices'][0]['token_ids']; comparisons={}
    for case in ['short-repeat','short-after-c64']:
        comparisons[case]=prefix_comparison(allrows[case][0]['response']['choices'][0]['token_ids'],cur)
    for candidate in ['tp4-k5-native-002','dp2tp2-k4-native-001']:
        ref=B/'results'/candidate/'canary-local-v2-01/short/0.json'
        if ref.exists():
            x=readj(ref);comparisons[candidate]={'path':str(ref),'sha256':sha(ref),'comparison':prefix_comparison(cur,x['response']['choices'][0]['token_ids'])}
    save('greedy-comparisons.json',{'comparisons':comparisons,'interpretation':'Exact-token diagnostics only. Different parallel reduction order, batch shape, and speculative topology may diverge; mismatch requires review and does not alone prove a bug. Success/acceptance rate does not establish numerical or model-quality equivalence.'})
    with logpath.open('rb') as f:f.seek(log_offset);tail=f.read().decode(errors='replace')
    (out/'service-log-delta.txt').write_text(tail)
    errors=[l for l in tail.splitlines() if 'Traceback' in l or ') ERROR ' in l]
    forbidden=[l for l in logpath.read_text(errors='replace').splitlines() if '[syn-c64-quota]' in l or '[task3-overlay]' in l]
    assert not errors and not forbidden,errors+forbidden
    summary={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'GPU_smoke_passed':True,'requests':sum(x['requests'] for x in summaries),'cases':summaries,'same_pp_repeat_exact':all(comparisons[x]['exact_equal'] for x in ['short-repeat','short-after-c64']),'source_sha256':sha(Path(__file__)),'formal_benchmark':False,'full_model_quality_established':False,'actual_graph_dispatch_instrumented':False,'scope':'Native PP4/TP1/DP1 fixed-DSpark-K4 API, token-count, zero-cache, actual rank/draft metadata, variable-batch and mixed-eligible transition smoke. Greedy token differences are recorded for review.'}
    save('summary.json',summary);print(json.dumps(summary),flush=True)
if __name__=='__main__':main()

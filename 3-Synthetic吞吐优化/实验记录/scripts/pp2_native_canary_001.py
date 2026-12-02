"""Root-run74request PP2DP2 transition smoke using immutable saved token IDs."""
from pp2_native_common_001 import *
import argparse,concurrent.futures,datetime,math,threading,urllib.error

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--label',default='canary-pp2-001');parser.add_argument('--metadata-label',default='startup-001');args=parser.parse_args();tag=label(args.label)
    owned=identity();qualified=qualify_metadata(label(args.metadata_label))
    directory=ROOT/'results'/RUN/tag;directory.mkdir(exist_ok=False)
    def save(name,value):(directory/name).write_text(json.dumps(value,indent=2))
    planpath=ROOT/'records/mixed-correctness-inputs-20261129.json';plan=readj(planpath)
    assert [x['case'] for x in plan['cases']]==['short','heterogeneous','c64','short-after']
    assert [len(x['requests']) for x in plan['cases']]==[1,8,64,1]
    baseline=ROOT/'results/context-alias-001/mixed-correctness-01'
    assert (baseline/'input-sha256.txt').read_text().strip()==sha(planpath),'baseline has a different saved input plan'
    save('service-identity.json',{'identity':owned,'script_sha256':sha(Path(__file__)),'common_sha256':sha(Path(__file__).with_name('pp2_native_common_001.py')),'metadata':qualified})
    (directory/'input-sha256.txt').write_text(sha(planpath)+'\n');save('workload.json',{'saved_plan':str(planpath),'input_sha256':sha(planpath),'cases':[{'case':x['case'],'requests':len(x['requests']),'input_lengths':sorted(set(len(y['prompt_ids']) for y in x['requests'])),'output_lengths':sorted(set(y['max_tokens'] for y in x['requests']))} for x in plan['cases']],'rank_mapping':'saved rank modulo2','temperature':0,'seed':42,'cache0_required':True,'note':'Workload exercises mixed/full-eligible transitions; actual dispatch uninstrumented. This is smoke, not formalbenchmark or accuracyproof.'})
    (directory/'metrics-before.txt').write_text(wait_idle());logpath=ROOT/'results'/RUN/'service.log';offset=logpath.stat().st_size
    comparisons=[];summaries=[];responses={};errors=[]
    for case in plan['cases']:
        name=case['case'];items=case['requests'];phase=directory/name;phase.mkdir();barrier=threading.Barrier(len(items));started=time.monotonic()
        def one(item):
            i=item['index'];rank=item['rank']%2;length=item['max_tokens'];ids=item['prompt_ids']
            assert ids and all(type(x) is int and x>=0 for x in ids)
            body={'model':'deepseek-v4-flash','prompt':ids,'max_tokens':length,'temperature':0,'seed':42,'ignore_eos':True,'return_token_ids':True,'cache_salt':'pp2-correctness-'+tag+'-'+name+'-'+str(i),'logprobs':3 if len(items)==1 else None}
            row={'index':i,'saved_rank':item['rank'],'routed_DP':rank,'prompt_sha256':hashlib.sha256(json.dumps(ids).encode()).hexdigest(),'input_tokens':len(ids),'output_tokens_requested':length}
            barrier.wait()
            try:
                t=time.monotonic();response=call('/v1/completions',body,rank,timeout=600);row['elapsed']=time.monotonic()-t
                choice=response['choices'][0];output=choice['token_ids'];usage=response['usage'];details=usage.get('prompt_tokens_details') or {}
                assert len(output)==usage['completion_tokens']==length
                assert usage['prompt_tokens']==len(ids) and all(type(x) is int and x>=0 for x in output)
                assert choice['finish_reason']=='length'
                assert 'cached_tokens' in details and details['cached_tokens']==0,('missing/nonzero cache evidence',details)
                if len(items)==1:
                    probabilities=choice['logprobs']['token_logprobs'];assert len(probabilities)==length and all(isinstance(x,(int,float)) and math.isfinite(x) for x in probabilities)
                row.update(response=response,output_sha256=hashlib.sha256(json.dumps(output).encode()).hexdigest())
            except Exception as error:
                row.update(error=type(error).__name__,message=str(error))
                if isinstance(error,urllib.error.HTTPError):row['body']=error.read().decode()[:5000]
            (phase/(str(i)+'.json')).write_text(json.dumps(row,indent=2));return row
        with concurrent.futures.ThreadPoolExecutor(len(items)) as pool:rows=list(pool.map(one,items))
        (phase/'metrics-after.txt').write_text(wait_idle(timeout=180));failures=[x for x in rows if 'error' in x];errors.extend(failures);responses[name]=rows
        for row in rows:
            reference=baseline/name/(str(row['index'])+'.json')
            if 'response' in row and reference.exists():
                ref=readj(reference)
                if 'response' in ref:
                    a=row['response']['choices'][0];b=ref['response']['choices'][0]
                    comparisons.append({'case':name,'index':row['index'],'baseline':str(reference),'baseline_sha256':sha(reference),'tokens':compare_tokens(a['token_ids'],b['token_ids']),'logprobs_equal':a.get('logprobs')==b.get('logprobs')})
        summary={'case':name,'requests':len(items),'elapsed':time.monotonic()-started,'errors':failures};summaries.append(summary);save('progress.json',summaries);save('baseline-token-comparisons.json',comparisons);print(json.dumps(summary),flush=True)
        if failures:break
    repeat=None
    if not errors:
        a=responses['short'][0]['response']['choices'][0];b=responses['short-after'][0]['response']['choices'][0]
        repeat={'tokens':compare_tokens(a['token_ids'],b['token_ids']),'logprobs_equal':a.get('logprobs')==b.get('logprobs')};save('repeat-token-comparison.json',repeat)
    with logpath.open('rb') as stream:stream.seek(offset);delta=stream.read().decode(errors='replace')
    (directory/'service-log-delta.txt').write_text(delta)
    service_errors=[line for line in delta.splitlines() if 'Traceback' in line or ') ERROR ' in line]
    overlays=[line for line in logpath.read_text(errors='replace').splitlines() if '[syn-c64-quota]' in line or '[task3-overlay]' in line]
    result={'UTC':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed_smoke':not errors and not service_errors and not overlays,'requests':sum(x['requests'] for x in summaries),'cases':summaries,'errors':errors,'service_errors':service_errors,'forbidden_overlays':overlays,'repeat':repeat,'baseline_compared':len(comparisons),'baseline_token_exact_matches':sum(x['tokens']['equal'] for x in comparisons),'input_sha256':sha(planpath),'script_sha256':sha(Path(__file__)),'formal_benchmark':False,'model_quality_established':False,'draft_ids_qualified':False,'actual_graph_dispatch_instrumented':False,'interpretation':'Native PP2 chain/API/token/count/cache/metadata smoke. Exact repeats and prior-reference differences preserved; success or acceptance is not accuracy proof.'}
    save('summary.json',result);print(json.dumps(result),flush=True)
    if not result['passed_smoke']:raise SystemExit(2)
if __name__=='__main__':main()

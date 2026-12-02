"""CPU-inert helpers for root-run PP2 metadata, smoke and owned stop."""
from pathlib import Path
import hashlib,json,os,re,time,urllib.request
ROOT=Path('/home/zoujiarui/aiinfra/task4/work/syn-c64-gpu0123-20261127')
RUN='pp2-dp2-k4-001';BASE='http://127.0.0.1:18011';CONFIG_SHA='d11272998b13e3edc3b21d1a9c95450c0ef1c4f63b3b663f86a877bd4520707a'
def readj(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def label(value):
    if not re.fullmatch('[A-Za-z0-9_-]+',value):raise ValueError('invalid evidence label')
    return value
def call(path,body=None,rank=None,timeout=240):
    headers={'Content-Type':'application/json'}
    if rank is not None:headers['X-data-parallel-rank']=str(rank)
    req=urllib.request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers=headers)
    with urllib.request.urlopen(req,timeout=timeout) as stream:
        raw=stream.read();return json.loads(raw) if raw else {}
def metrics():
    with urllib.request.urlopen(BASE+'/metrics',timeout=10) as stream:return stream.read().decode()
def idle_series(text):
    rows=[row for row in text.splitlines() if row.startswith(('vllm:num_requests_running{','vllm:num_requests_waiting{'))]
    assert len(rows)==4,('PP2DP2 requires exactly4 running/waiting metric series',rows)
    return rows

def wait_idle(timeout=120):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        text=metrics();rows=idle_series(text)
        if all(float(row.split()[-1])==0 for row in rows):return text
        time.sleep(.5)
    raise RuntimeError('PP2DP2 did not drain: '+repr(rows))

def identity():
    directory=ROOT/'results'/RUN;config=ROOT/'configs'/(RUN+'.json');c=readj(config);launch=readj(directory/'launch.json')
    assert sha(config)==CONFIG_SHA==launch['config_sha256']
    assert launch['run']==RUN and launch['gpu_ids']==[0,1,2,3]
    pid=launch['pid'];assert os.getpgid(pid)==launch['pgid']==pid
    cmd=[x.decode() for x in Path('/proc',str(pid),'cmdline').read_bytes().split(b'\0') if x]
    assert cmd==c['argv'] or cmd[-len(c['argv']):]==c['argv'],('live process differs from pinned argv',cmd)
    env=dict(x.split(b'=',1) for x in Path('/proc',str(pid),'environ').read_bytes().split(b'\0') if b'=' in x)
    assert env[b'CUDA_VISIBLE_DEVICES']==b'0,1,2,3' and env[b'TASK4_RUNTIME']==b'0'
    assert env[b'VLLM_PP_LAYER_PARTITION']==b'23,20' and not any(k.startswith(b'TASK3_') for k in env)
    assert env[b'PYTHONPATH']==str(ROOT/'runtime/patches').encode()
    manifest=readj(directory/'prepared-manifest.json')
    for rel,digest in manifest['pins'].items():assert sha(ROOT/rel)==digest,('prepared source changed',rel)
    return {'launch':launch,'live_cmdline':cmd,'prepared_manifest_sha256':sha(directory/'prepared-manifest.json')}

def metadata_files(tag):
    return [ROOT/'results'/RUN/('metadata-'+label(tag))/f'dp{dp}-pp{pp}.json' for dp in range(2) for pp in range(2)]

def qualify_metadata(tag):
    rows=[]
    for index,path in enumerate(metadata_files(tag)):
        value=readj(path);dp,pp=divmod(index,2)
        assert (value['dp_rank'],value['pp_rank'],value['tp_rank'],value['physical_gpu'])==(dp,pp,0,index),value
        assert value['group_sizes']['pp']==value['group_sizes']['dp']==2 and value['group_sizes']['tp']==1
        assert value['expert_parallel_enabled'] is False
        assert value['max_num_seqs']==32 and value['max_num_batched_tokens']==8576 and value['async_scheduling']
        assert value['cache_dtype_config']=='fp8_ds_mla'
        assert (value['target']['start_layer'],value['target']['end_layer'])==((0,23) if pp==0 else (23,43))
        assert value['target']['aux_hidden_layers']==[41,42,43]
        assert (value['draft'] is not None)==(pp==1) and (value['speculator'] is not None)==(pp==1)
        if pp==1:assert value['draft']['num_layers']==3
        assert value['graphs'] and value['graphs']['captured'] and 'FULL_DECODE_ONLY' in value['graphs']['mode']
        assert value['workspace_capacity_bytes']==432*1024**2
        assert value['workspace_actual_buffers'] and all(x['bytes']==432*1024**2 for x in value['workspace_actual_buffers'])
        available=value.get('available_kv_cache_memory_bytes')
        assert isinstance(available,(int,float)) and available>=6*1024**3,('need measured>=6GiB KV headroom on every stage',path,available)
        pool=value.get('extensible_kv_cache');assert pool and pool['committed_blocks']>0 and pool['bytes_per_block']>0,('nativeKV pool not committed',path,pool)
        experts=[x for x in value['target']['moe_backends'] if x.get('quant_mode')]
        assert all(x['quant_mode']=='w4a8_mx' and x['source_format']=='fp4_e8m0_k32' for x in experts),'unexpected backend mode when exposed'
        # B12xExperts is not an nn.Module; current running metadata may omit it.
        # Preserve that limitation instead of treating an empty list as proof.
        rows.append({'path':str(path),'sha256':sha(path),'dp':dp,'pp':pp,'physical_gpu':index,'pid':value['pid'],'target_layers':[value['target']['start_layer'],value['target']['end_layer']],'draft_layers':0 if pp==0 else value['draft']['num_layers'],'available_KV_GiB':available/1024**3,'pool':pool,'allocated_GiB':value['memory']['allocated']/1024**3,'graphs':value['graphs'],'backend_metadata_exposed':bool(experts),'backend_metadata_limit':None if experts else 'running metadata does not traverse nonmodule layer.quant_method.moe_kernel.fused_experts; pinned config/source selectsB12X'})
    return rows

def compare_tokens(current,reference):
    n=min(len(current),len(reference));k=next((i for i in range(n) if current[i]!=reference[i]),n)
    return {'equal':current==reference,'common_prefix':k,'current_tokens':len(current),'reference_tokens':len(reference),'first_difference':None if current==reference else k}

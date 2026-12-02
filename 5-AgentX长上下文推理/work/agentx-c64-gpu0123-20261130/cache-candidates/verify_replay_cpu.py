#!/usr/bin/env python3
"""Exercise exact original SharedFSReplay.run/request with a CPU-only fake HTTP server.

No CUDA imports, GPU probes, live process access, server writes or network.
"""
from contextlib import redirect_stdout
import copy
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('isolated_replay',HERE/'replay_shared_fs.py')
helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)


def fail(fn):
    try:fn()
    except (RuntimeError,ValueError):return
    raise AssertionError('Expected rejection')


def native_fixture(root):
    sources=json.load(open('/tmp/agentx2000-replay-sources.json'))
    note=json.load(open('/tmp/agentx2000-replay-note.json'))
    for relative,record in sources.items():
        path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(record['text'])
    raw=json.load(open('/tmp/agentx2000-replay-raw.json'))
    (root/'work/peak006-nccl-ab/replay_agentx_shared_fs_offload.py').write_bytes(base64.b64decode(raw['base64']))
    note_path=root/'scripts/screen_qnorm_long_history.py'
    note_path.write_text(next(iter(note.values()))['text'])
    helper.ROOT=root
    return helper.import_original()


def run_native(native,root,*,shared,wrong_output=False):
    service=root/'results/agentx-2000-cpu'
    service.mkdir(parents=True,exist_ok=True)
    out=service/('shared-wrong' if wrong_output else 'shared' if shared else 'cold')
    out.mkdir()
    args=SimpleNamespace(service_run=service.name,service_dir=service,service=helper.BASE,
        output=out,context=65536,settle_s=0,expect_cross_rank=shared,
        token_ids=True,record_output_token_ids=True)
    initial=dict(pid=123)
    original=native.SharedFSReplay
    isolated=helper.replay_class(native)
    assert isolated.run is original.run and isolated.request is original.request

    class Fake(isolated):
        def __init__(self):
            super().__init__(args,initial)
            self.calls=[]
            self.fs_phase=0
            self.cross_rank_salts={}
        def service_pid(self):return initial['pid']
        def transport(self,path,data=None,*,rank=None,timeout=10):
            if path=='/tokenize':return io.BytesIO(json.dumps({'tokens':[3,8,19,7,21]}).encode())
            if path=='/v1/completions':
                assert self.service==helper.BASE and rank in range(4)
                assert data['model']=='deepseek-v4-flash' and data['temperature']==0
                assert data['ignore_eos'] and not data['add_special_tokens'] and data['return_token_ids']
                body=dict(data)
                lane=int(data['cache_salt'].rsplit('-',1)[1])
                n=len(body['prompt']);output=body['max_tokens']
                if n==65536:cached=0;phase='prime';assert output==1 and lane==rank
                elif n==66560:cached=65536;phase='same';assert output==32 and lane==rank
                else:
                    assert n==58368 and output==32
                    phase='cross' if lane<4 else 'fresh'
                    cached=57344 if shared and phase=='cross' else 0
                    if phase=='cross':assert int(body['cache_salt'].rsplit('-',1)[1])==(rank-1)%4
                    else:assert lane in (8,9,10,11)
                self.calls.append(dict(phase=phase,rank=rank,lane=lane,cached=cached))
                ids=list(range(100,100+output))
                if wrong_output and phase=='cross' and rank==2:ids[3]+=1
                usage=dict(prompt_tokens=n,completion_tokens=output,prompt_tokens_details={'cached_tokens':cached})
                payload=dict(choices=[dict(token_ids=ids,text='t',finish_reason='length')],usage=usage)
                return io.BytesIO(('data: '+json.dumps(payload)+'\n\ndata: [DONE]\n\n').encode())
            if path=='/metrics':
                # Native run has before_prime,after_prime,after_cross,after_fresh plus final snapshot.
                self.fs_phase+=1
                phase=self.fs_phase
                lines=[]
                for r in range(4):
                    labels=f'model_name="deepseek-v4-flash",engine="{r}"'
                    for name in ('num_requests_running','num_requests_waiting'):
                        lines.append(f'vllm:{name}{{{labels}}} 0')
                    for name,val in dict(read_bytes_total=1003520*224 if shared and phase>=3 else 0,
                                         write_bytes_total=1003520*224 if shared and phase>=2 else 0,
                                         promotion_job_failures_total=0,cascade_job_failures_total=0).items():
                        lines.append(f'vllm:kv_offload_tiering_{name}{{{labels},tier="1:fs"}} {val}')
                    lines.append(f'vllm:prompt_tokens_cached_by_source_total{{{labels},source="disk"}} {57344 if shared and phase>=3 else 0}')
                return io.BytesIO(('\n'.join(lines)+'\n').encode())
            raise AssertionError(path)
    replay=Fake()
    base=sys.modules['replay_agentx_peak006_mixed'].Replay
    assert isolated.http is not original.http
    with redirect_stdout(io.StringIO()):
        with patch.object(native.time,'sleep',lambda _:None), patch.object(base,'http',Fake.transport):
            assert replay.run(123)
    summary=json.load(open(out/'summary.json'))
    qualification=helper.qualify_summary(summary)
    assert qualification['passed'] is (not wrong_output)
    assert helper.qualify_ledger(out/'requests.jsonl')['passed'] is (not wrong_output)
    rows=[json.loads(x) for x in (out/'requests.jsonl').read_text().splitlines()]
    assert len(rows)==16 and all(x['ok'] and x['sse_done'] and len(x['output_token_ids'])==x['output_requested'] for x in rows)
    assert {p:sum(x['phase']==p for x in replay.calls) for p in ('prime','cross','same','fresh')}==dict.fromkeys(('prime','cross','same','fresh'),4)
    assert json.load(open(out/'manifest.json'))['branch_shared_tokens']==57344
    return {'original_native_body':True,'original_native_request':True,'full_output_ids':True,
            'cache_passed':summary['passed_cache_checks'],'final_passed':qualification['passed']}


def main():
    old_root=helper.ROOT
    with tempfile.TemporaryDirectory(prefix='agentx-replay-cpu-') as d:
        root=Path(d).resolve()
        native=native_fixture(root)
        results={'cold':run_native(native,root,shared=False),'shared':run_native(native,root,shared=True),
                 'wrong_output_rejected':run_native(native,root,shared=True,wrong_output=True)}
        fail(lambda:helper.validated_paths(root/'results/agentx-peak006-old',root/'elsewhere'))
        fail(lambda:helper.validated_paths(root/'results/agentx-2000-cpu',root/'outside'))
        fail(lambda:helper.validated_paths(root/'results/agentx-2000-cpu',root/'results/agentx-2000-cpu'))
        fail(lambda:helper.qualify_summary({'passed_cache_checks':True,'output_comparisons':[]})['passed'] or (_ for _ in ()).throw(ValueError()))
        # Module source drift fails before any imported native body can execute.
        path=root/'scripts/screen_qnorm_long_history.py';path.write_text(path.read_text()+'\n# drift\n')
        fail(helper.import_original)
    helper.ROOT=old_root
    assert not any(k in sys.modules for k in ('torch','vllm','triton'))
    print(json.dumps({'cpu_only':True,'native_replay_scenarios':results,'path_and_source_rejections':True,
        'GPU_network_or_process_probes':False},indent=2))


if __name__=='__main__':main()

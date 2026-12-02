"""Fresh-worker bounded teacher-forced TARGET logits observer. Default disarmed."""
from __future__ import annotations
from functools import wraps
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import struct
import threading
import time

TASK=Path('/home/zoujiarui/aiinfra/task4')
_STATE=None
MAX_ROWS=8
MAX_PROMPT=65536
VOCAB=129280


def token_hash(ids):
    if any(type(i)is not int or not 0<=i<VOCAB for i in ids):raise ValueError('Invalid0731token IDs')
    return sha256(b''.join(struct.pack('<I',i)for i in ids)).hexdigest()


class Observer:
    def __init__(self,rank,generation):
        if rank not in range(4):raise RuntimeError('Physical0123 DP only')
        self.rank=rank;self.generation=generation;self.armed=False;self.stage=None
        self.requests={};self.records=[];self.errors=[];self.last_state=None;self.pending=None
        self.lock=threading.Lock()
    def arm(self,stage,output,prompts):
        if self.armed:raise RuntimeError('Alreadyarmed')
        if not isinstance(stage,str)or not stage.isalnum()or len(stage)>40:raise ValueError('Boundedstage nonce required')
        out=Path(output).resolve();result=TASK/'results'/self.generation
        if out.parent!=result or not out.name.startswith('target-probe-'):raise RuntimeError('Ownfreshresults output only')
        if not 1<=len(prompts)<=MAX_ROWS:raise ValueError('Boundedstaged prompts required')
        staged={}
        for p in prompts:
            ids=p['tokens'];label=p['label'];rank=p['rank']
            if not isinstance(label,str)or len(label)>80 or rank not in range(4)or not 1<=len(ids)<=MAX_PROMPT:raise ValueError('Promptstage envelope')
            key=(rank,token_hash(ids))
            if key in staged:raise ValueError('Duplicate staged rank/prompt')
            staged[key]=dict(label=label,tokens=list(ids),hash=key[1])
        out.mkdir(exist_ok=True)
        if any(out.glob('rank'+str(self.rank)+'-'+stage+'-*')):raise RuntimeError('Existing rank/stage capture refuses overwrite')
        self.out=out;self.stage=stage;self.staged=staged;self.armed=True
        self.requests={};self.records=[];self.errors=[];self.last_state=None;self.pending=None
        self.persist()
        if hasattr(self,'enable'):
            try:self.enable()
            except Exception as error:
                self.armed=False;self.errors.append('armbinding: '+str(error));self.persist();raise
        return self.status()
    def disarm(self):
        self.armed=False
        if hasattr(self,'disable'):self.disable()
        self.persist();return self.status()
    def status(self):return dict(rank=self.rank,generation=self.generation,armed=self.armed,stage=self.stage,records=len(self.records),errors=self.errors,
        records_metadata=self.records,staged_expected=[dict(label=p['label'],rank=r,prompt_sha256=h,prompt_tokens=len(p['tokens']))for(r,h),p in getattr(self,'staged',{}).items()],scope='target finalteacherforced logitrow only; nodraftlogits; nofullqualityclaim')
    def fail(self,message):
        self.errors.append(str(message));self.armed=False
        if hasattr(self,'disable'):self.disable()
        self.persist()
        raise RuntimeError('Targetprobe: '+str(message))
    def persist(self):
        if self.stage is None or not hasattr(self,'out'):return
        path=self.out/('rank'+str(self.rank)+'-'+self.stage+'-status.json')
        temp=path.with_suffix('.tmp')
        temp.write_text(json.dumps(self.status(),indent=2));temp.replace(path)
    def add(self,scheduler_output):
        if not self.armed:return
        for req in scheduler_output.scheduled_new_reqs:
            ids=list(req.prefill_token_ids);key=(self.rank,token_hash(ids))
            if key not in self.staged:continue
            if req.sampling_params.max_tokens!=1:self.fail('Onlyteacherforced max_tokens1 requests allowed')
            if req.req_id in self.requests:self.fail('Duplicate request identity')
            item=self.staged[key]
            if any(v['label']==item['label']for v in self.requests.values()):self.fail('Stagedprompt consumed twice')
            self.requests[req.req_id]=dict(item,req_id=req.req_id,observations=0)
    def executed(self,runner,previous):
        if not self.armed:return
        state=runner.execute_model_state
        if state is None:return
        relevant=any(r in self.requests for r in state.input_batch.req_ids)
        if not relevant:return
        if state is previous or state is self.last_state:self.fail('Stale/no-forward ExecuteModelState')
        self.last_state=state;self.pending=dict(state=state,batch=state.input_batch,ordinal=len(self.records))
    def sample_context(self,runner,batch):
        if not self.armed or not any(r in self.requests for r in batch.req_ids):return None
        if self.pending is None or self.pending['batch']is not batch:self.fail('Unmatched execute/sample batch identity')
        if runner.batch_sharder is not None:self.fail('TPbatchsharding unsupported byteacherforcedprobe')
        if batch.num_reqs>32 or batch.num_tokens>8576:self.fail('Boundedbatch envelope')
        indices=batch.logits_indices.detach().cpu().tolist()
        if len(indices)>224:self.fail('Boundedlogitsrow envelope')
        cu=list(map(int,batch.cu_num_logits_np));qs=list(map(int,batch.query_start_loc_np))
        if len(cu)!=batch.num_reqs+1 or len(qs)<batch.num_reqs+1:self.fail('Requestrowmetadata mismatch')
        qs=qs[:batch.num_reqs+1] # Native FULL graphs retain padded request starts.
        if len(batch.req_ids)!=batch.num_reqs or cu[0]!=0 or cu[-1]!=len(indices) or any(a>b for a,b in zip(cu,cu[1:])) or qs[0]!=0 or qs[-1]!=batch.num_tokens or any(a>b for a,b in zip(qs,qs[1:])):self.fail('Native rowpartition differs')
        selected=[]
        for b,reqid in enumerate(batch.req_ids):
            if reqid not in self.requests:continue
            request=self.requests[reqid];n=len(request['tokens'])
            for logitrow in range(cu[b],cu[b+1]):
                tokenrow=int(indices[logitrow])
                if not qs[b]<=tokenrow<qs[b+1]:self.fail('Logitsrow requestownership mismatch')
                pos=int(batch.positions[tokenrow].detach().cpu().item())
                if pos!=n-1:continue # Partialprefill rows are deliberately notqualified.
                queryid=int(batch.input_ids[tokenrow].detach().cpu().item())
                if queryid!=request['tokens'][pos]:self.fail('Actualquery token differs fromforcedprefix')
                qids=batch.input_ids[qs[b]:qs[b+1]].detach().cpu().tolist()
                qpos=batch.positions[qs[b]:qs[b+1]].detach().cpu().tolist()
                if len(qpos)!=len(qids)or qpos!=list(range(qpos[0],qpos[0]+len(qpos)))or any(not 0<=p<n or request['tokens'][p]!=t for p,t in zip(qpos,qids)):self.fail('Actualquery context diverges fromforcedprefix')
                key=dict(label=request['label'],rank=self.rank,prefix_sha256=token_hash(request['tokens'][:pos+1]),position=pos,query_token=queryid)
                if request['observations']or any(r['key']==key for r in self.records):self.fail('Duplicate finaltargetrow observation')
                selected.append(dict(logitrow=logitrow,key=key,req_id=reqid,query_ids=qids,query_positions=qpos,
                    query_ids_sha256=token_hash(qids),logits_indices=indices,request_query_extent=[qs[b],qs[b+1]],
                    execute_ordinal=self.pending['ordinal'],state_identity=id(self.pending['state'])))
        return selected
    def capture(self,logits,selected):
        if not selected:return
        if logits.ndim!=2 or logits.shape[1]!=VOCAB:self.fail('Fulltargetvocabulary contract differs')
        if len(self.records)+len(selected)>MAX_ROWS:self.fail('Capturebudgetexceeded')
        for row in selected:
            index=row['logitrow']
            if index>=logits.shape[0]:self.fail('Actualtargetlogitsrow missing')
            cpu=logits[index].detach().float().cpu().contiguous()
            import torch
            if not bool(torch.isfinite(cpu).all()):self.fail('Nonfinitetargetlogits')
            raw=cpu.numpy().astype('<f4',copy=False).tobytes();name='rank'+str(self.rank)+'-'+self.stage+'-row'+str(len(self.records))+'.f32'
            with(self.out/name).open('xb')as f:f.write(raw)
            record=dict(row,shape=list(cpu.shape),dtype='float32',vocab_complete=True,
                file=name,sha256=sha256(raw).hexdigest(),bytes=len(raw),generation=self.generation,stage=self.stage,
                kind='target',original_compute_calls=1,selected_finalprompt_row=True)
            self.records.append(record);self.requests[row['req_id']]['observations']+=1
        self.persist()


def attach_bindings(observer,owner,originals,wrappers):
    """Leave native methods untouched while disarmed; bind only in drained gates."""
    if set(originals)!=set(wrappers):raise RuntimeError('Exact native wrapper set required')
    def enable():
        if any(getattr(owner,name)is not fn for name,fn in originals.items()):raise RuntimeError('Native runner methods changed before arm')
        for name,fn in wrappers.items():setattr(owner,name,fn)
    def disable():
        if all(getattr(owner,name)is fn for name,fn in originals.items()):return
        if any(getattr(owner,name)is not fn for name,fn in wrappers.items()):raise RuntimeError('Probe binding drift; refuse overwriting another wrapper')
        for name,fn in originals.items():setattr(owner,name,fn)
    observer.enable=enable;observer.disable=disable


def install(worker):
    global _STATE
    if _STATE is not None:raise RuntimeError('Fresh targetprobe worker required')
    if os.environ.get('TASK4_TARGET_PROBE')!='1' or os.environ.get('CUDA_VISIBLE_DEVICES')!='0,1,2,3':raise RuntimeError('ExplicitGPU0123 targetprobe only')
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.model_states.interface import ModelState
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState
    from vllm.v1.worker.gpu import input_batch as input_batch_module
    from vllm.v1.worker.gpu import model_states as model_states_module
    runner_path=Path(inspect.getsourcefile(GPUModelRunner))
    interface=Path(inspect.getsourcefile(ModelState))
    pins=json.loads((Path(__file__).parent/'source-evidence.json').read_text())
    for path in(runner_path,interface,Path(inspect.getsourcefile(DefaultModelState)),Path(input_batch_module.__file__),Path(model_states_module.__file__)):
        if sha256(path.read_bytes()).hexdigest()!=pins[str(path)]['sha256']:raise RuntimeError('Native targetprobe source drift')
    if DefaultModelState.compute_sample_logits is not ModelState.compute_sample_logits:raise RuntimeError('Default target consumer override')
    methods={name:getattr(GPUModelRunner,name)for name in('add_requests','execute_model','sample')}
    for name,fn in methods.items():
        if Path(inspect.getsourcefile(inspect.unwrap(fn))).resolve()!=runner_path:raise RuntimeError('Unexpected runner wrapper origin '+name)
    observer=Observer(worker.vllm_config.parallel_config.data_parallel_rank,os.environ['TASK4_LAUNCH_GENERATION'])
    original_add=methods['add_requests'];original_execute=methods['execute_model'];original_sample=methods['sample']
    @wraps(original_add)
    def add(self,scheduler_output):
        result=original_add(self,scheduler_output)
        if observer.armed:observer.add(scheduler_output)
        return result
    @wraps(original_execute)
    def execute(self,*args,**kwargs):
        if not observer.armed:return original_execute(self,*args,**kwargs)
        previous=self.execute_model_state
        result=original_execute(self,*args,**kwargs)
        observer.executed(self,previous)
        return result
    @wraps(original_sample)
    def sample(self,hidden_states,input_batch,grammar_output):
        if not observer.armed:return original_sample(self,hidden_states,input_batch,grammar_output)
        if not any(r in observer.requests for r in input_batch.req_ids):return original_sample(self,hidden_states,input_batch,grammar_output)
        if not observer.lock.acquire(blocking=False):observer.fail('Concurrenttargetsampleunsupported')
        try:
            selected=observer.sample_context(self,input_batch)
            if selected is None:return original_sample(self,hidden_states,input_batch,grammar_output)
            state=self.model_state;old=state.compute_sample_logits
            had_instance='compute_sample_logits'in getattr(state,'__dict__',{})
            previous_instance=getattr(state,'__dict__',{}).get('compute_sample_logits')
            if (getattr(old,'__func__',None)is not ModelState.compute_sample_logits
                or getattr(old,'__self__',None)is not state):observer.fail('Original ModelState targetlogitsconsumer required')
            calls=0
            def compute(actual_hidden):
                nonlocal calls
                calls+=1
                if calls>1:observer.fail('Targetlogitsconsumer invokedmorethanonce')
                result=old(actual_hidden)
                observer.capture(result,selected)
                return result
            state.compute_sample_logits=compute
            try:
                result=original_sample(self,hidden_states,input_batch,grammar_output)
                if calls!=1:observer.fail('No actual targetlogitscomputation')
                return result
            finally:
                if had_instance:state.compute_sample_logits=previous_instance
                else:del state.compute_sample_logits
        finally:observer.lock.release()
    attach_bindings(observer,GPUModelRunner,methods,dict(add_requests=add,execute_model=execute,sample=sample))
    _STATE=observer
    return observer.status()


def arm(stage,output,prompts):
    if _STATE is None:raise RuntimeError('Probe notinstalled')
    return _STATE.arm(stage,output,prompts)

def disarm():
    if _STATE is None:raise RuntimeError('Probe notinstalled')
    return _STATE.disarm()

def status():return {'installed':False}if _STATE is None else _STATE.status()

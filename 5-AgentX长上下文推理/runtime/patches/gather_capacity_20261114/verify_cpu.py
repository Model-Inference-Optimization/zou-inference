#!/usr/bin/env python3
"""Actual CPU tensors plus stream/event protocol tests; no CUDA initialization."""
from pathlib import Path
import json,sys,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gather_capacity_20261114.pool import GatherBestFitPool,StreamFence,capacity_bytes,owner_domain
from workspace_reuse_20261114.pool import ScratchPool


def key(owner=0,stream=101,call=0,index=0):return ('moe-gather',(owner,0),stream,'comm',call,index)


def main():
    assert not torch.cuda.is_initialized()
    assert owner_domain(key(stream=1,call=0))==owner_domain(key(stream=2,call=3,index=4))
    assert owner_domain(key(owner=0))!=owner_domain(key(owner=1))
    for n in [0,1,255,256,257,4096,1048576,32768*4304]:
        assert capacity_bytes(n)>=max(1,n)
        assert capacity_bytes(n)<=max(256,int(max(1,n)*1.25)+256)
    pool=GatherBestFitPool(max_cached_bytes=1024**2)
    a=pool.acquire(key(),(17,16),torch.bfloat16,'cpu',capacity_shape=(32768,16));a.tensor.fill_(3)
    b=pool.acquire(key(stream=202,call=1),(7,32),torch.bfloat16,'cpu',capacity_shape=(32768,32));b.tensor.fill_(5)
    assert a.tensor.untyped_storage().data_ptr()!=b.tensor.untyped_storage().data_ptr()
    assert bool((a.tensor==3).all()) and bool((b.tensor==5).all())
    aptr=a.tensor.untyped_storage().data_ptr();a.release()
    c=pool.acquire(key(stream=999,call=9,index=9),(8,16),torch.bfloat16,'cpu',capacity_shape=(32768,16))
    assert c.tensor.untyped_storage().data_ptr()==aptr
    c.tensor.fill_(7);assert bool((b.tensor==5).all());b.release();c.release()
    try:c.release()
    except RuntimeError:pass
    else:raise AssertionError('double release accepted')
    assert pool.status()['active_leases']==0
    # Every release records a fence, even when its producer and consumer are
    # the same stream. Later sharing excludes stream identity from the key.
    log=[]
    class E:
        def __init__(self):self.ready=False
        def record(self,s):log.append(('record',s.name));self.ready=False
        def query(self):log.append(('query',));return self.ready
    class S:
        def __init__(self,n):self.name=n
        def wait_event(self,e):log.append(('wait',self.name))
    f=StreamFence(event_factory=E);s0,s1=S('first'),S('second')
    assert not f.wait(s0);f.record(s0);assert f.wait(s1);f.record(s1)
    assert log==[('record','first'),('wait','second'),('record','second')]
    assert not f.completed();f.event.ready=True;assert f.completed()
    # Eviction is bounded/nonblocking, cannot touch active slots.
    small=GatherBestFitPool(max_cached_bytes=4096)
    x=small.acquire(key(),(1024,),torch.uint8,'cpu');x.tensor.fill_(9)
    y=small.acquire(key(owner=1),(2048,),torch.uint8,'cpu');y.tensor.fill_(11)
    assert small.acquire(key(owner=2),(4096,),torch.uint8,'cpu') is None
    x.release();y.release()
    z=small.acquire(key(owner=2),(4096,),torch.uint8,'cpu');assert z is not None
    assert small.status()['nonblocking_evictions']>=2;z.release()
    assert small.status()['cached_bytes']<=4096
    # Same sequence, actual CPU tensors, scaled field widths. This diagnoses
    # allocator fragmentation, not GPU or model throughput.
    vectors=[(4220,127,119,1140),(128,123,116,1140),(127,4216,1140,1140),
        (126,4220,1140,1140),(124,128,1137,8056),(4220,125,1136,377),
        (128,114,1140,118),(128,4206,1140,4212),(128,128,128,128)]
    def replay(cls):
        p=cls(max_cached_bytes=8*1024**2);fallback=0
        for repeat in range(8):
            for step,counts in enumerate(vectors):
                leases=[];rows=sum(counts)
                for call in range(4):
                    for i,(width,dt) in enumerate([(16,torch.uint8),(1,torch.uint8),(6,torch.float32),(6,torch.int32)]):
                        lease=p.acquire(key(step%2,101+step%3,call,i),(rows,width),dt,'cpu',capacity_shape=(32768,width))
                        if lease is None:fallback+=1
                        else:
                            lease.tensor.fill_(repeat+1);leases.append(lease)
                for lease in leases:lease.release()
        assert p.status()['active_leases']==0
        return {'fallbacks':fallback,'status':p.status()}
    old,new=replay(ScratchPool),replay(GatherBestFitPool)
    assert new['fallbacks']<old['fallbacks']
    assert not torch.cuda.is_initialized()
    result={'passed':True,'CUDA_initialized':False,'tensor_cases':'role sharing, active lease isolation, shape reuse, owner isolation, bounded eviction',
        'event_cases':'same-stream release retained; cross-producer wait before reuse; query is nonblocking',
        'sequence_limit':'Actual CPU tensor replay with scaled widths; not a performance claim',
        'legacy':old,'candidate':new}
    (Path(__file__).parent/'cpu-evidence.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()

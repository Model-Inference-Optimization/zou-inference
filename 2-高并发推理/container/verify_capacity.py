#!/usr/bin/env python3
"""Standard-library capacity fixture; no actual allocations/GPU/subprocess/network."""
import importlib.util,json,sys
from pathlib import Path
p=Path(__file__).with_name('check_capacity.py')
spec=importlib.util.spec_from_file_location('capacity_fixture',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
G=m.GIB
passed=[]
def fail(call,text):
    try:call()
    except (RuntimeError,ValueError) as e:assert text in str(e),(text,str(e))
    else:raise AssertionError('Expected refusal '+text)
base=dict(primary_bytes=384*G,host_available=448*G,shm_available=448*G,disk_available=64*G,cgroups=[])
assert m.assess(**base)['native_primary_bytes']==384*G;passed.append('384-GiB-native-plus64-host-headroom')
for key,value,text in [('host_available',447*G,'Physical'),('shm_available',16*G,'/dev/shm'),('disk_available',31*G,'filesystem')]:
    fail(lambda key=key,value=value:m.assess(**{**base,key:value}),text)
    passed.append('reject-'+key)
parent={'kind':'v2','path':'/cg/parent','limit':512*G,'current':65*G}
leaf={'kind':'v2','path':'/cg/parent/leaf','limit':1024*G,'current':1*G}
fail(lambda:m.assess(**{**base,'cgroups':[leaf,parent]}),'ancestor');passed.append('parent-limit-stricter-than-leaf')
assert m.assess(**{**base,'cgroups':[{'path':'unlimited','limit':None,'current':1*G}]})['passed'];passed.append('unlimited-does-not-replace-physical-check')
assert m.native_primary_bytes(['vllm','--kv-offloading-size','96','--kv-offloading-backend','native','--data-parallel-size','4'])==384*G
assert m.native_primary_bytes(['vllm','--data-parallel-size','4'])==0;passed.append('actual-cli-budget-no-synthetic-offload-invention')
fail(lambda:m.native_primary_bytes(['--kv-offloading-size','96','--kv-offloading-backend','other']),'native');passed.append('unsupported-backend-fails-closed')
mount='29 23 0:26 / /cg rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup rw'
assert [(k,str(p)) for k,p in m.cgroup_ancestors('0::/parent/leaf',mount)]==[('v2','/cg/parent/leaf'),('v2','/cg/parent'),('v2','/cg')];passed.append('v2-all-visible-ancestors')
mount='29 23 0:26 /host/subtree /cg rw - cgroup2 cgroup rw'
assert [(k,str(p)) for k,p in m.cgroup_ancestors('0::/',mount)]==[('v2','/cg')];passed.append('cgroup-namespace-root')
mount='29 23 0:26 / /cg/memory rw - cgroup cgroup rw,memory'
assert len(m.cgroup_ancestors('4:memory:/parent/leaf',mount))==3;passed.append('v1-all-visible-ancestors')
fail(lambda:m.cgroup_ancestors('0::/../../escape',mount),'Unsafe');passed.append('unsafe-membership-refused')
fail(lambda:m.cgroup_ancestors('0::/parent',''), 'resolve');passed.append('unresolved-memory-cgroup-refused')
for value in ['-1','nan','1.0','True','']:
    fail(lambda value=value:m._integer(value),'Malformed')
passed.append('invalid-limit-values-refused')
# Exercise full reader without allocating RAM: fake proc+cgroup roots and statvfs.
import tempfile,types
with tempfile.TemporaryDirectory() as temp:
    base=Path(temp);proc=base/'proc';(proc/'self').mkdir(parents=True)
    cg=base/'cgroup';leaf=cg/'parent/leaf';leaf.mkdir(parents=True)
    shm=base/'shm';shm.mkdir();disk=base/'disk';disk.mkdir()
    for node,current in [(leaf,1),(leaf.parent,2)]:
        (node/'memory.max').write_text(str(1024*G));(node/'memory.current').write_text(str(current*G))
    (proc/'meminfo').write_text('MemAvailable: 600000000 kB\n')
    (proc/'self/cgroup').write_text('0::/parent/leaf\n')
    (proc/'self/mountinfo').write_text(f'29 23 0:26 / {cg} rw - cgroup2 cgroup rw\n30 23 0:27 / {shm} rw - tmpfs tmpfs rw\n')
    native_statvfs=m.os.statvfs
    m.os.statvfs=lambda p:types.SimpleNamespace(f_bavail=512*G,f_frsize=1)
    try:
        observed=m.check(['--kv-offloading-size','96','--kv-offloading-backend','native','--data-parallel-size','4'],disk_path=disk,proc_root=proc,shm_path=shm)
        assert len(observed['memory_cgroup_ancestors'])==2 and observed['passed']
        (leaf/'memory.max').unlink()
        try:m.check(['--data-parallel-size','4'],disk_path=disk,proc_root=proc,shm_path=shm)
        except FileNotFoundError:pass
        else:raise AssertionError('Missing leaf controls must fail closed')
    finally:m.os.statvfs=native_statvfs
passed.append('full-reader-visible-root-without-controls-and-missing-leaf-refusal')
assert not {'torch','vllm','triton'} & sys.modules.keys()
print(json.dumps({'passed':len(passed),'groups':passed,'GPU_probed':False,'allocated_RAM':False,'mounts_changed':False},indent=2))

"""Read-only tmpfs plan/preflight. Never mount, stop processes, or query GPUs.

Default help and --fixture do not read host resource state. --inspect reads only
procfs/cgroupfs and statvfs. Mount/unmount command strings are plans, not actions.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import time

GIB=1<<30
WORK=Path('/home/zoujiarui/aiinfra/task4/work/agentx-c64-gpu0123-20261130')


def unescape_mount(value):
    return re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),value)


def mounts(text):
    result=[]
    for line in text.splitlines():
        parts=line.split();sep=parts.index('-')
        result.append(dict(id=int(parts[0]),root=unescape_mount(parts[3]),
            path=unescape_mount(parts[4]),options=parts[5].split(','),
            fs=parts[sep+1],source=unescape_mount(parts[sep+2]),
            super_options=parts[sep+3].split(',')))
    return result


def cgroup_locations(cgroup_text,mount_text):
    """Map process cgroup to memory mount namespace and all visible ancestors.

    A mount root below / hides enforcing ancestors; reject rather than assuming
    they are unlimited. Root missing memory.max/current is allowed only at the
    actual hierarchy root; intermediate missing/read failures are blockers.
    """
    records=[line.split(':',2) for line in cgroup_text.splitlines()]
    entries=mounts(mount_text)
    v2=next((path for _,ctrl,path in records if ctrl==''),None)
    if v2 is not None:
        choices=[m for m in entries if m['fs']=='cgroup2']
        kind='v2';group=v2
    else:
        group=next((path for _,ctrl,path in records if 'memory'in ctrl.split(',')),None)
        choices=[m for m in entries if m['fs']=='cgroup' and 'memory'in m['super_options']]
        kind='v1'
    if group is None or not choices:raise ValueError('Memory cgroup hierarchy not visible')
    compatible=[]
    for m in choices:
        try:relative=PurePosixPath(group).relative_to(m['root'])
        except ValueError:continue
        compatible.append((len(PurePosixPath(m['root']).parts),m,relative))
    if not compatible:raise ValueError('Process cgroup cannot be mapped to mount')
    _,mount,relative=max(compatible,key=lambda x:x[0])
    if mount['root']!='/':raise ValueError('Hidden memory-cgroup ancestors require host-side inspection')
    root=Path(mount['path']);leaf=root/str(relative);ancestors=[];p=leaf
    while True:
        ancestors.append(str(p))
        if p==root:break
        if root not in p.parents:raise ValueError('Invalid cgroup path traversal')
        p=p.parent
    return kind,root,ancestors


def cgroup_snapshot(pid='self'):
    cg=Path(f'/proc/{pid}/cgroup').read_text()
    # Must inspect the target process mount namespace, not an unrelated login.
    mi=Path(f'/proc/{pid}/mountinfo').read_text()
    kind,root,ancestors=cgroup_locations(cg,mi)
    # Different mount namespace cannot be read by resolving its mount paths in
    # our namespace; root must enter its own launch namespace and rerun there.
    if os.readlink(f'/proc/{pid}/ns/mnt')!=os.readlink('/proc/self/ns/mnt'):
        raise ValueError('Target mount namespace differs; rerun in actual launch namespace')
    rows=[]
    for name in ancestors:
        p=Path(name);is_root=p==root
        if kind=='v2':
            required=['memory.max','memory.current']
            if is_root and not (p/'memory.max').exists():
                if 'memory'not in (p/'cgroup.controllers').read_text().split():
                    raise ValueError('Memory controller absent at hierarchy root')
                rows.append(dict(path=name,root_unlimited=True));continue
            limits={}
            for filename in required+['memory.high']:
                value=(p/filename).read_text().strip()
                limits[filename]=None if value=='max' else int(value)
            current=limits['memory.current']
            maxima=[limits[x]for x in ['memory.max','memory.high']if limits[x]is not None]
            headroom=min(max(0,x-current)for x in maxima)if maxima else None
            row=dict(path=name,current=current,max=limits['memory.max'],high=limits['memory.high'],headroom=headroom)
            if (p/'memory.events').exists():row['events']={k:int(v)for l in (p/'memory.events').read_text().splitlines()for k,v in [l.split()]}
        else:
            limit=int((p/'memory.limit_in_bytes').read_text());current=int((p/'memory.usage_in_bytes').read_text())
            # Kernel unlimited sentinel is near signed LONG_MAX, not host RAM.
            hard=None if limit>=1<<60 else limit
            row=dict(path=name,current=current,max=hard,headroom=None if hard is None else max(0,hard-current))
            if (p/'memory.memsw.limit_in_bytes').exists():
                combined=int((p/'memory.memsw.limit_in_bytes').read_text())
                combined_current=int((p/'memory.memsw.usage_in_bytes').read_text())
                if combined<1<<60:row['headroom']=min(row['headroom']if row['headroom']is not None else combined,max(0,combined-combined_current))
        rows.append(row)
    values=[x['headroom']for x in rows if x.get('headroom')is not None]
    return dict(kind=kind,process=pid,cgroup=cg,ancestors=rows,
        headroom=min(values)if values else None,mount_namespace=os.readlink('/proc/self/ns/mnt'))


def snapshot(pid='self',target=None):
    memory={}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key,value=line.split(':',1);words=value.split()
        memory[key]=int(words[0])*(1024 if len(words)>1 and words[1]=='kB'else 1)
    data=dict(unix=time.time(),memory={k:memory[k]for k in ['MemTotal','MemAvailable','Shmem','SwapTotal','SwapFree']},
        cgroup=cgroup_snapshot(pid))
    if target:
        target=Path(target);st=os.statvfs(target)
        exact=[m for m in mounts(Path('/proc/self/mountinfo').read_text())if m['path']==str(target)]
        data['target']=dict(path=str(target),realpath=str(target.resolve()),uid=target.stat().st_uid,
            device=target.stat().st_dev,total=st.f_blocks*st.f_frsize,available=st.f_bavail*st.f_frsize,
            inodes=st.f_favail,mount=exact[0]if len(exact)==1 else None)
    return data


def admission(data,*,mount_gib=320,new_primary_gib=384,reserve_gib=256,extra_gib=32):
    if mount_gib not in (320,384)or new_primary_gib not in (0,384):raise ValueError('Reviewed mount/primary envelope only')
    if reserve_gib<256 or extra_gib<32:raise ValueError('At least256GiB reserve plus32GiB overhead required')
    physical=data['memory']['MemAvailable'];cg=data['cgroup']['headroom']
    effective=min(physical,cg)if cg is not None else physical
    required=(mount_gib+new_primary_gib+reserve_gib+extra_gib)*GIB
    return dict(passed=effective>=required,effective_available=effective,required=required,
        mount_bytes=mount_gib*GIB,new_primary_bytes=new_primary_gib*GIB,
        preserved_headroom_bytes=reserve_gib*GIB,extra_bytes=extra_gib*GIB,
        swap_total=data['memory']['SwapTotal'],swap_is_not_capacity=True,
        note='Fresh launch uses new_primary_gib384 after old own service has stopped; already prefaulted same generation recheck uses0. Never assume old384will be reclaimed without measuring.')


def mount_plan(run,mount_gib,uid=1002,gid=1002):
    if not re.fullmatch(r'agentx-2000-[A-Za-z0-9_-]+',run):raise ValueError('Isolated generation id required')
    if mount_gib not in (320,384):raise ValueError('Reviewed mount320or384GiB required')
    target=WORK/'tmpfs'/run/'shared-kv'
    opts=f'size={mount_gib}G,nr_inodes=1000000,mode=0700,uid={uid},gid={gid},nosuid,nodev,noexec'
    return dict(target=str(target),mount_gib=mount_gib,nominal_data_cap_gib=mount_gib-16,
        commands=[shlex.join(['install','-d','-m','0700',str(target)]),
                  shlex.join(['sudo','mount','-t','tmpfs','-o',opts,'tmpfs',str(target)])],
        unmount_command=shlex.join(['sudo','umount',str(target)]),
        executed=False,requirements=['Preflight after old service+I/O stopped and shared384GiB released',
            'Target must be newly created private empty nonsymlink and not already mounted',
            'Verify exacttmpfs mount/statvfs from actual launch namespace before ledger/config',
            'No remount/devshm/global changes; archive ownmetrics before normal unmount; no force/lazy'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inspect',action='store_true')
    p.add_argument('--fixture',type=Path);p.add_argument('--pid',default='self')
    p.add_argument('--mount-gib',type=int,choices=(320,384),default=320)
    p.add_argument('--new-primary-gib',type=int,choices=(0,384),default=384)
    p.add_argument('--target',type=Path);p.add_argument('--run-id')
    a=p.parse_args();result={'resource_reads':False,'mount_executed':False,'GPU_queries':False}
    if a.fixture:data=json.loads(a.fixture.read_text())
    elif a.inspect:data=snapshot(a.pid,a.target);result['resource_reads']=True
    else:data=None
    if data:result.update(snapshot=data,admission=admission(data,mount_gib=a.mount_gib,new_primary_gib=a.new_primary_gib))
    if a.run_id:result['plan']=mount_plan(a.run_id,a.mount_gib)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

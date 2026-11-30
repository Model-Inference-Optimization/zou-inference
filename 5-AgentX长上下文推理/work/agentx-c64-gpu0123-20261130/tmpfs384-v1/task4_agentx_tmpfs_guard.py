"""Shared cumulative admission ledger for one private mounted tmpfs generation.

Never evicts, deletes KV, refunds failures/duplicates, or changes native reads.
Explicit operator prepare() is separate from runtime store admission.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid
from task4_agentx_tmpfs_preflight import GIB,WORK,mounts,snapshot

MAGIC='agentx-own-tmpfs-kv-v1'


def expected_root(run):
    from task4_agentx_tmpfs_preflight import mount_plan
    return Path(mount_plan(run,320)['target'])


def private(path,directory=False):
    p=Path(path);s=p.lstat()
    if p.is_symlink()or s.st_uid!=os.getuid()or s.st_mode&0o077:
        raise ValueError('Exact private owned nonsymlink required')
    if not (stat.S_ISDIR(s.st_mode)if directory else stat.S_ISREG(s.st_mode)):
        raise ValueError('Unexpected coordination file type')
    return s


def mounted(root,run):
    root=Path(root)
    if root!=expected_root(run)or root.resolve()!=root:raise ValueError('Exact own mount root required')
    s=private(root,True)
    exact=[m for m in mounts(Path('/proc/self/mountinfo').read_text())if m['path']==str(root)]
    if len(exact)!=1 or exact[0]['fs']!='tmpfs':raise ValueError('Own exact tmpfs mount missing')
    return s,exact[0]


def atomic(root,state):
    temporary=Path(root)/'.reservation.next'
    fd=os.open(temporary,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,'w')as f:json.dump(state,f,sort_keys=True)
    os.replace(temporary,Path(root)/'.reservation.json')


def prepare(root,run,*,mount_bytes,file_cap_bytes,block_bytes,config_sha):
    s,m=mounted(root,run);root=Path(root);v=os.statvfs(root)
    if any(root.iterdir()):raise ValueError('Fresh empty mounted namespace required')
    if mount_bytes not in (320*GIB,384*GIB)or not 0<file_cap_bytes<=mount_bytes-16*GIB:
        raise ValueError('Reviewed mount/file cap envelope required')
    if not mount_bytes-4096<=v.f_blocks*v.f_frsize<=mount_bytes+4096:
        raise ValueError('Mount total size differs from explicit plan')
    owner=dict(magic=MAGIC,run=run,root=str(root),uid=os.getuid(),device=s.st_dev,
        mount_id=m['id'],mount_bytes=mount_bytes,file_cap_bytes=file_cap_bytes,
        block_bytes=block_bytes,config_sha256=config_sha,nonce=uuid.uuid4().hex)
    for name,value in [('.agentx-owner.json',owner),('.reservation.json',dict(charged_bytes=0,completed_bytes=0,accepted_batches=0))]:
        fd=os.open(root/name,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,'w')as f:json.dump(value,f,sort_keys=True)
    (root/'.reservation.lock').touch(mode=0o600,exist_ok=False)
    return owner


def read_owner(root,run):
    s,m=mounted(root,run);root=Path(root);private(root/'.agentx-owner.json')
    o=json.loads((root/'.agentx-owner.json').read_text())
    if (o.get('magic')!=MAGIC or o.get('run')!=run or o.get('root')!=str(root)or
            o.get('uid')!=os.getuid()or o.get('device')!=s.st_dev or o.get('mount_id')!=m['id']):
        raise ValueError('Own namespace mount/owner identity differs')
    return o


def decision(state,*,amount,cap,free_bytes,mem_available,cgroup_headroom,
             inodes,floor=16*GIB,memory_reserve=256*GIB,extra=32*GIB):
    charge=state['charged_bytes'];done=state['completed_bytes']
    if any(type(x)is not int or x<0 for x in (charge,done,amount,cap))or not done<=charge<=cap:
        raise ValueError('Reservation bounds violated')
    pending=charge-done
    physical=min(mem_available,cgroup_headroom)if cgroup_headroom is not None else mem_available
    return (charge+amount<=cap and free_bytes>=floor+pending+amount and
        physical>=memory_reserve+extra+pending+amount and inodes>16)


def reserve(root,run,num_blocks,block_bytes,cap,floor=16*GIB):
    if type(num_blocks)is not int or num_blocks<0:raise ValueError('Nonnegative native block count required')
    owner=read_owner(root,run);root=Path(root)
    if owner['file_cap_bytes']!=cap or owner['block_bytes']!=block_bytes:raise ValueError('Reservation geometry differs')
    for n in ['.reservation.lock','.reservation.json']:private(root/n)
    with (root/'.reservation.lock').open('r+')as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        state=json.loads((root/'.reservation.json').read_text());snap=snapshot('self',root)
        if snap['target']['mount']['id']!=owner['mount_id']:raise ValueError('Namespace mount changed')
        accepted=decision(state,amount=num_blocks*block_bytes,cap=cap,
            free_bytes=snap['target']['available'],mem_available=snap['memory']['MemAvailable'],
            cgroup_headroom=snap['cgroup']['headroom'],inodes=snap['target']['inodes'],floor=floor)
        if accepted:
            state['charged_bytes']+=num_blocks*block_bytes;state['accepted_batches']+=1;atomic(root,state)
        return accepted


def complete(root,run,num_bytes):
    if type(num_bytes)is not int or num_bytes<0:raise ValueError('Native completion byte count required')
    read_owner(root,run);root=Path(root)
    for n in ['.reservation.lock','.reservation.json']:private(root/n)
    with (root/'.reservation.lock').open('r+')as f:
        fcntl.flock(f,fcntl.LOCK_EX);state=json.loads((root/'.reservation.json').read_text())
        state['completed_bytes']=min(state['charged_bytes'],state['completed_bytes']+num_bytes)
        atomic(root,state)

#!/usr/bin/env python3
"""Fail before GPU init if host/cgroup/shared-memory headroom cannot hold native KV."""
from __future__ import annotations
import json
import os
from pathlib import Path, PurePosixPath
import re

GIB = 1024 ** 3
HEADROOM_BYTES = 64 * GIB
IPC_HEADROOM_BYTES = 8 * GIB
DISK_HEADROOM_BYTES = 32 * GIB


def native_primary_bytes(argv):
    """vLLM native offload CLI value is GiB per DP process; preserve actual argv."""
    def value(flag, default=None):
        if argv.count(flag) > 1:
            raise ValueError('Duplicate capacity option: ' + flag)
        return argv[argv.index(flag) + 1] if flag in argv else default
    raw = value('--kv-offloading-size')
    if raw is None:
        return 0
    if value('--kv-offloading-backend') != 'native':
        raise ValueError('Capacity guard only qualifies the native KV backend')
    gib = float(raw)
    dp = int(value('--data-parallel-size', '1'))
    if not 0 < gib < 16384 or not 1 <= dp <= 4096:
        raise ValueError('Invalid native KV size/DP count')
    return int(gib * GIB) * dp


def _unescape(value):
    return re.sub(r'\\([0-7]{3})', lambda m: chr(int(m[1], 8)), value)


def cgroup_ancestors(cgroup_text, mountinfo_text):
    """Resolve every visible v1 memory/v2 cgroup ancestor, including mount root."""
    memberships = []
    for line in cgroup_text.splitlines():
        pieces = line.split(':', 2)
        if len(pieces) != 3:
            raise ValueError('Malformed /proc/self/cgroup')
        _, controllers, member = pieces
        if controllers == '' or 'memory' in controllers.split(','):
            path = PurePosixPath(member)
            if not path.is_absolute() or '..' in path.parts:
                raise ValueError('Unsafe cgroup membership')
            memberships.append(('v2' if controllers == '' else 'v1', path))
    found = []
    for line in mountinfo_text.splitlines():
        left, separator, right = line.partition(' - ')
        if not separator:
            continue
        fields, tail = left.split(), right.split()
        if len(fields) < 6 or len(tail) < 3:
            continue
        kind = 'v2' if tail[0] == 'cgroup2' else 'v1' if tail[0] == 'cgroup' and 'memory' in tail[2].split(',') else None
        if kind is None:
            continue
        mountroot = PurePosixPath(_unescape(fields[3]))
        mountpoint = Path(_unescape(fields[4]))
        for version, member in memberships:
            if version != kind:
                continue
            # A cgroup namespace may present membership / even when the mount
            # shows its host subtree as root. Only visible ancestors are read.
            if member == PurePosixPath('/'):
                relative = PurePosixPath('.')
            else:
                try:
                    relative = member.relative_to(mountroot)
                except ValueError:
                    continue
            current = mountpoint.joinpath(*relative.parts)
            while True:
                item = (kind, current)
                if item not in found:
                    found.append(item)
                if current == mountpoint:
                    break
                if not current.is_relative_to(mountpoint):
                    raise ValueError('Cgroup escaped its mount')
                current = current.parent
    if memberships and not found:
        raise RuntimeError('Cannot resolve memory cgroup limits; refusing unchecked launch')
    return found


def _integer(text, *, unlimited=False):
    value = text.strip()
    if unlimited and value == 'max':
        return None
    if not re.fullmatch(r'[0-9]+', value):
        raise ValueError('Malformed memory control value')
    number = int(value)
    # v1 unlimited sentinel is near LONG_MAX, not available physical memory.
    return None if unlimited and number >= (1 << 60) else number


def assess(*, primary_bytes, host_available, shm_available, disk_available, cgroups):
    if type(primary_bytes) is not int or primary_bytes < 0:
        raise ValueError('Invalid primary byte budget')
    host_required = primary_bytes + HEADROOM_BYTES
    shm_required = primary_bytes + IPC_HEADROOM_BYTES
    if any(type(v) is not int or v < 0 for v in (host_available, shm_available, disk_available)):
        raise ValueError('Invalid capacity observation')
    if host_available < host_required:
        raise RuntimeError('Physical MemAvailable insufficient: need native KV + 64 GiB headroom')
    if shm_available < shm_required:
        raise RuntimeError('/dev/shm available insufficient: need native KV + 8 GiB IPC headroom')
    if disk_available < DISK_HEADROOM_BYTES:
        raise RuntimeError('Result/cache filesystem has less than 32 GiB free')
    for item in cgroups:
        limit, current = item['limit'], item['current']
        if current < 0 or (limit is not None and limit < 0):
            raise ValueError('Invalid cgroup memory accounting')
        if limit is not None and max(0, limit-current) < host_required:
            raise RuntimeError('Memory cgroup ancestor headroom insufficient: ' + item['path'])
    return {'passed': True, 'native_primary_bytes': primary_bytes,
            'required_host_available_bytes': host_required,
            'required_shm_available_bytes': shm_required,
            'required_disk_available_bytes': DISK_HEADROOM_BYTES,
            'host_available_bytes': host_available, 'shm_available_bytes': shm_available,
            'disk_available_bytes': disk_available, 'memory_cgroup_ancestors': cgroups,
            'allocated_bytes_by_check': 0, 'gpu_probed': False,
            'reservation': False}


def check(argv, *, disk_path, proc_root=Path('/proc'), shm_path=Path('/dev/shm')):
    fields = {}
    for line in (proc_root / 'meminfo').read_text().splitlines():
        key, _, raw = line.partition(':')
        if key == 'MemAvailable':
            words = raw.split()
            if len(words) != 2 or words[1] != 'kB':
                raise ValueError('Malformed MemAvailable')
            fields[key] = _integer(words[0]) * 1024
    if 'MemAvailable' not in fields:
        raise RuntimeError('Linux MemAvailable is required')
    groups = []
    for kind, path in cgroup_ancestors((proc_root / 'self/cgroup').read_text(),
                                     (proc_root / 'self/mountinfo').read_text()):
        limit_name, current_name = ('memory.max', 'memory.current') if kind == 'v2' else ('memory.limit_in_bytes', 'memory.usage_in_bytes')
        # Hierarchy roots can expose neither control (v1 and host v2 root).
        # Missing controls below a mount root remain an error, not unlimited.
        limit_path, current_path = path / limit_name, path / current_name
        mount_roots = {Path(_unescape(line.partition(' - ')[0].split()[4]))
                       for line in (proc_root / 'self/mountinfo').read_text().splitlines()
                       if line.partition(' - ')[1] and len(line.partition(' - ')[0].split()) > 4
                       and line.partition(' - ')[2].split()[0] in ('cgroup', 'cgroup2')}
        if not limit_path.exists() and not current_path.exists() and path in mount_roots:
            continue
        groups.append({'kind': kind, 'path': str(path),
                       'limit': _integer(limit_path.read_text(), unlimited=True),
                       'current': _integer(current_path.read_text())})
    mount_lines=(proc_root / 'self/mountinfo').read_text().splitlines()
    shm_mounts=[line.partition(' - ')[2].split()[0] for line in mount_lines
                if line.partition(' - ')[0].split()[4:5]==[str(shm_path)] and line.partition(' - ')[1]]
    if shm_path.is_symlink() or shm_mounts!=['tmpfs']:
        raise RuntimeError('/dev/shm must be its own tmpfs mount')
    shm = os.statvfs(shm_path)
    disk = Path(disk_path).resolve()
    while not disk.exists():
        disk = disk.parent
    space = os.statvfs(disk)
    return assess(primary_bytes=native_primary_bytes(argv), host_available=fields['MemAvailable'],
                  shm_available=shm.f_bavail * shm.f_frsize,
                  disk_available=space.f_bavail * space.f_frsize, cgroups=groups)


def check_capacity(*, cpu_gib_per_rank=96, ranks=4, reserve_gib=64, disk_path=None):
    """AgentX/C128 shared API: inspect capacity without importing GPU packages."""
    if type(ranks) is not int or ranks < 1 or ranks > 4096:
        raise ValueError('Invalid DP rank count')
    if type(cpu_gib_per_rank) not in (int, float) or not 0 <= cpu_gib_per_rank < 16384:
        raise ValueError('Invalid native KV GiB per rank')
    if reserve_gib != 64:
        raise ValueError('This reproduction contract requires 64 GiB host headroom')
    argv=['--data-parallel-size',str(ranks)]
    if cpu_gib_per_rank:
        argv += ['--kv-offloading-size',str(cpu_gib_per_rank),'--kv-offloading-backend','native']
    return check(argv,disk_path=Path(disk_path) if disk_path is not None else Path(__file__).resolve().parents[1]/'results')

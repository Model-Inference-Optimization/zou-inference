"""Explicit operator-only new mount owner initialization; never mounts/launches.

Default dry-run reads only candidate JSON. --prepare-owner writes coordination
files only inside the exact fresh own mounted tree after read-only admission.
"""
import argparse
import hashlib
import json
from pathlib import Path
from task4_agentx_tmpfs_preflight import GIB,admission,snapshot
from task4_agentx_tmpfs_guard import prepare


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--prepare-owner',action='store_true');a=p.parse_args()
    raw=a.config.read_bytes();cfg=json.loads(raw);spec=cfg['tmpfs_candidate']
    result=dict(root=spec['root'],config_sha256=hashlib.sha256(raw).hexdigest(),coordination_written=False,
                mount_executed=False,services_changed=False,GPU_queried=False)
    if a.prepare_owner:
        data=snapshot('self',spec['root'])
        check=admission(data,mount_gib=spec['mount_gib'],new_primary_gib=384)
        if not check['passed']:raise RuntimeError('Fresh384GiBprimary plusfullmount plus256GiBreserve and32GiBoverhead not admitted')
        owner=prepare(spec['root'],cfg['id'],mount_bytes=spec['mount_gib']*GIB,
            file_cap_bytes=spec['file_cap_gib']*GIB,block_bytes=1003520,config_sha=result['config_sha256'])
        result.update(coordination_written=True,owner=owner,admission=check)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()

"""CPU-only policy/config/ledger concurrency tests using temporary small files."""
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
import task4_agentx_tmpfs_guard as guard
import task4_agentx_tmpfs_preflight as preflight
import prepare_config

GIB=1<<30
ROOT=Path(__file__).resolve().parent


class Checks(unittest.TestCase):
    def fixture(self,available=874,headroom=None):
        return dict(memory=dict(MemAvailable=available*GIB,SwapTotal=0),cgroup=dict(headroom=headroom))

    def test_no_old_primary_reclaim_assumption(self):
        for mount in (320,384):
            self.assertFalse(preflight.admission(self.fixture(),mount_gib=mount,new_primary_gib=384)['passed'])
            self.assertTrue(preflight.admission(self.fixture(),mount_gib=mount,new_primary_gib=0)['passed'])
            self.assertTrue(preflight.admission(self.fixture(1258),mount_gib=mount,new_primary_gib=384)['passed'])

    def test_cgroup_lower_ancestor_and_high_watermark_limit(self):
        self.assertFalse(preflight.admission(self.fixture(1258,900*GIB),mount_gib=384)['passed'])
        self.assertTrue(preflight.admission(self.fixture(1258,1100*GIB),mount_gib=384)['passed'])

    def test_namespace_mapping_v2_and_v1_ancestors(self):
        mi='1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n'
        kind,root,parents=preflight.cgroup_locations('0::/user.slice/a/session.scope\n',mi)
        self.assertEqual(kind,'v2');self.assertEqual(parents[-1],'/sys/fs/cgroup')
        self.assertEqual(len(parents),4)
        mi='1 0 0:1 / /sys/fs/cgroup/memory rw - cgroup memory rw,memory\n'
        kind,root,parents=preflight.cgroup_locations('2:cpu:/x\n3:memory:/a/b\n',mi)
        self.assertEqual(kind,'v1');self.assertEqual(parents[0],'/sys/fs/cgroup/memory/a/b')
        hidden='1 0 0:1 /a /sys/fs/cgroup rw - cgroup2 cgroup rw\n'
        with self.assertRaisesRegex(ValueError,'Hidden'):preflight.cgroup_locations('0::/a/b\n',hidden)

    def test_mount_plan_is_print_only_and_exact(self):
        p=preflight.mount_plan('agentx-2000-tmpfs-unit',384)
        self.assertFalse(p['executed']);self.assertTrue(p['target'].startswith(str(preflight.WORK)))
        self.assertEqual(p['nominal_data_cap_gib'],368)
        self.assertNotIn('/dev/shm',p['commands'][1]);self.assertNotIn('--lazy',p['unmount_command'])
        for run in ['../other','foreign','agentx-2000-a/b']:
            with self.assertRaises(ValueError):preflight.mount_plan(run,320)

    def test_pending_reservation_and_no_swap_capacity(self):
        state=dict(charged_bytes=20,completed_bytes=5)
        kw=dict(amount=10,cap=100,free_bytes=40,mem_available=100,cgroup_headroom=None,inodes=100,
                floor=16,memory_reserve=20,extra=8)
        self.assertFalse(guard.decision(state,**kw)) # 40<16+15+10
        kw['free_bytes']=50;self.assertTrue(guard.decision(state,**kw))
        kw['cgroup_headroom']=50;self.assertFalse(guard.decision(state,**kw))
        with self.assertRaises(ValueError):guard.decision(dict(charged_bytes=5,completed_bytes=6),**kw)

    def test_cross_thread_whole_generation_cap_cannot_oversubscribe(self):
        with TemporaryDirectory(prefix='own-tmpfs-cpu-')as name:
            root=Path(name);root.chmod(0o700);(root/'.reservation.lock').touch(mode=0o600)
            (root/'.reservation.json').write_text(json.dumps(dict(charged_bytes=0,completed_bytes=0,accepted_batches=0)))
            (root/'.reservation.json').chmod(0o600)
            cap=100;owner=dict(file_cap_bytes=cap,block_bytes=10,mount_id=9)
            snap=dict(target=dict(mount=dict(id=9),available=1000*GIB,inodes=1000),
                memory=dict(MemAvailable=1000*GIB),cgroup=dict(headroom=None))
            with patch.object(guard,'read_owner',return_value=owner),patch.object(guard,'snapshot',return_value=snap):
                with ThreadPoolExecutor(max_workers=8)as pool:
                    results=list(pool.map(lambda _:guard.reserve(root,'run',1,10,cap,floor=1),range(80)))
                self.assertEqual(sum(results),10)
                d=json.loads((root/'.reservation.json').read_text());self.assertEqual(d['charged_bytes'],cap)
                guard.complete(root,'run',70)
                d=json.loads((root/'.reservation.json').read_text());self.assertEqual(d['completed_bytes'],70)
                self.assertFalse(guard.reserve(root,'run',1,10,cap,floor=1)) # completed is never a refund

    def test_prepare_parent_bytes_and_narrow_changes(self):
        raw=(ROOT/'parent-config.json').read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),prepare_config.PARENT_SHA)
        p=json.loads(raw);x=prepare_config.prepare(raw,'agentx-2000-tmpfs-unit',str(preflight.WORK/'tmpfs-candidate'),384)
        self.assertEqual(p['argv'][p['argv'].index('--worker-extension-cls')+1],x['argv'][x['argv'].index('--worker-extension-cls')+1])
        allowed={'--kv-transfer-config','--profiler-config'}
        for i,(a,b)in enumerate(zip(p['argv'],x['argv'])):
            if a!=b:self.assertIn(p['argv'][i-1],allowed)
        for key in p['environment']:
            if key not in {'PYTHONPATH','TASK4_LAUNCH_GENERATION','TASK4_WORKLOAD_SNAPSHOT_ROOT'}:
                self.assertEqual(p['environment'][key],x['environment'][key],key)
        tier=json.loads(prepare_config.opt(x['argv'],'--kv-transfer-config'))['kv_connector_extra_config']['secondary_tiers'][0]
        self.assertEqual(tier['root_dir'],tier['backpressure']['root_dir'])
        self.assertEqual(tier['backpressure']['file_cap_bytes'],368*GIB)
        self.assertEqual(prepare_config.opt(x['argv'],'--kv-offloading-size'),'96')
        self.assertEqual(prepare_config.opt(x['argv'],'--prefix-cache-retention-interval'),'2048')


if __name__=='__main__':unittest.main(verbosity=2)

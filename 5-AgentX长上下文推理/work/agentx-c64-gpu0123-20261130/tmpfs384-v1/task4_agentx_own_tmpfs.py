"""Out-of-tree own tmpfs budget; native positive lookup and KV bytes retained."""
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector,DropStorePolicy
from task4_agentx_negative_lookup import AgentXNegativeProbeFileSystemTierManager
import task4_agentx_tmpfs_guard as guard
from hashlib import sha256
from pathlib import Path
import json
import sys


def verify_sources():
    import vllm
    own=Path(__file__).resolve().parent
    pins=json.loads((own/'source-pins.json').read_text())
    for relative,want in pins['candidate'].items():
        if sha256((own/relative).read_bytes()).hexdigest()!=want:raise RuntimeError('Own tmpfs candidate source drift: '+relative)
    native=Path(vllm.__file__).resolve().parent
    for relative,want in pins['vllm'].items():
        if sha256((native/relative).read_bytes()).hexdigest()!=want:raise RuntimeError('Own tmpfs native source drift: '+relative)
    for name,want in pins['loaded_modules'].items():
        module=sys.modules.get(name)
        if module is None or sha256(Path(module.__file__).read_bytes()).hexdigest()!=want:
            raise RuntimeError('Own tmpfs parent module source drift: '+name)


class OwnTmpfsCapacityDetector(BackpressureDetector):
    def __init__(self,*,root_dir,run_id,min_free_bytes,file_cap_bytes,block_bytes,policy=None):
        verify_sources()
        if policy is not None and not isinstance(policy,DropStorePolicy):raise ValueError('Native DropStorePolicy required')
        super().__init__(policy=policy or DropStorePolicy())
        if min_free_bytes!=16*guard.GIB or block_bytes!=1003520:raise ValueError('Reviewed floor/stride required')
        self.root,self.run,self.floor,self.cap,self.block_bytes=root_dir,run_id,min_free_bytes,file_cap_bytes,block_bytes
        owner=guard.read_owner(self.root,self.run)
        if owner['file_cap_bytes']!=self.cap or owner['block_bytes']!=self.block_bytes:raise ValueError('Own budget differs')
        self.failed=False

    def should_store(self,num_blocks):
        accepted=False
        if not self.failed:
            try:accepted=guard.reserve(self.root,self.run,num_blocks,self.block_bytes,self.cap,self.floor)
            except (OSError,ValueError,KeyError,TypeError):self.failed=True
        if not accepted:self.policy.on_store_skipped(num_blocks)
        return accepted

    def on_store_completed(self,elapsed_s,num_bytes):
        try:guard.complete(self.root,self.run,num_bytes)
        except (OSError,ValueError,KeyError,TypeError):self.failed=True

    def on_store_failed(self):
        # Native temporary and failed/duplicate reservations remain charged.
        # No unsafe refund and no read/positive lookup alteration.
        return

    def is_under_pressure(self):
        if self.failed:return True
        try:
            o=guard.read_owner(self.root,self.run)
            s=guard.snapshot('self',self.root)
            head=s['cgroup']['headroom'];physical=min(s['memory']['MemAvailable'],head)if head is not None else s['memory']['MemAvailable']
            return s['target']['available']<=self.floor or physical<288*guard.GIB
        except (OSError,ValueError,KeyError,TypeError):return True

    def reset(self):self.policy.reset()


class OwnTmpfsNegativeFileSystemTierManager(AgentXNegativeProbeFileSystemTierManager):
    def __init__(self,*,tier_type,**kwargs):
        super().__init__(tier_type=tier_type,**kwargs)
        try:
            if (type(self.bp_detector)is not OwnTmpfsCapacityDetector or
                    self.bp_detector.block_bytes!=self._block_size):
                raise ValueError('Actual native KV stride/detector differs from admitted budget')
        except BaseException:
            self.shutdown();raise

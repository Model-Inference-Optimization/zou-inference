"""Bounded synchronous missing-file verdicts; all actual KV transfers stay native."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import time

from task4_agentx_buffered_fs import AgentXBufferedFileSystemTierManager
from vllm.v1.kv_offload.tiering import async_lookup
from vllm.v1.kv_offload.tiering.fs import manager

ASYNC_SHA='bd23f71daaf557dc68784b750b20aa6c653fbcfa661590dc7c262d245b22b636'
FS_SHA='dd11778f238311a6cee5cd9cd660996b101fcacf2300e566d0b0ef717428fd8b'


class NegativeProbeLookupManager(manager.FsAsyncLookupManager):
    """Resolve only actual ENOENT before a native asynchronous scheduling retry.

    Existing files, unresolved/in-flight states and budget exhaustion retain
    the native asynchronous path. No positive cache verdict is fabricated.
    A single stat syscall can exceed the time budget; this is a metadata-I/O
    risk, not a hard preemptive deadline.
    """
    def __init__(self,*,tier,tier_type,max_probes=64,probe_budget_s=.002):
        if not 1<=max_probes<=128 or not 0<probe_budget_s<=.005:
            raise ValueError('Bounded metadata-probe budget required')
        self.max_probes=max_probes;self.probe_budget_s=probe_budget_s
        self._probes=0;self._probe_elapsed=0.;self.counts=Counter()
        super().__init__(tier=tier,tier_type=tier_type)

    def lookup(self,key,req_context):
        result=super().lookup(key,req_context)
        if result is not None:return result
        state=self._lookup_state.get(key)
        if state is None or state.phase is not async_lookup.LookupPhase.PENDING:return None
        if self._probes>=self.max_probes or self._probe_elapsed>=self.probe_budget_s:
            self.counts['budget_fallback']+=1;return None
        self._probes+=1;started=time.monotonic();missing=False
        try:
            os.stat(self._tier.file_mapper.get_file_name(key))
            self.counts['exists_async_fallback']+=1
        except FileNotFoundError:
            missing=True
        except OSError:
            # Native worker retains its original exception/exists semantics.
            self.counts['stat_error_async_fallback']+=1
        finally:
            self._probe_elapsed+=time.monotonic()-started
        if not missing:return None
        # Same generation invalidation protocol as native mark_present: pending
        # queue entries are obsolete and flush skips them before phase checks.
        state.generation=self._next_generation;self._next_generation+=1
        state.result=False;state.phase=async_lookup.LookupPhase.RESOLVED
        self.counts['missing_resolved_without_retry']+=1
        return False

    def flush(self):
        super().flush()
        self._probes=0;self._probe_elapsed=0.


class AgentXNegativeProbeFileSystemTierManager(AgentXBufferedFileSystemTierManager):
    def __init__(self,*,tier_type,negative_probe_max=64,negative_probe_budget_ms=2.,**kwargs):
        if tier_type!=type(self).__name__:raise ValueError('Unexpected negative-probe tier')
        for module,want in [(manager,FS_SHA),(async_lookup,ASYNC_SHA)]:
            if sha256(Path(module.__file__).read_bytes()).hexdigest()!=want:
                raise RuntimeError('Native lookup source drift '+str(module.__file__))
        super().__init__(tier_type=tier_type,**kwargs)
        old=self._lookup_manager
        if type(old)is not manager.FsAsyncLookupManager:
            raise RuntimeError('Expected original fresh filesystem lookup manager')
        if old._lookup_state or old._lookup_batch or old._req_keys:
            raise RuntimeError('Install negative-probe lookup before requests')
        old.shutdown()
        self._lookup_manager=NegativeProbeLookupManager(tier=self,tier_type='fs',
            max_probes=negative_probe_max,probe_budget_s=negative_probe_budget_ms/1000.)
        manager.logger.info('Task4 bounded negative FS metadata probe enabled: %s',json.dumps(dict(
            max_probes=negative_probe_max,budget_ms=negative_probe_budget_ms,
            positive_lookup='native async',promotion='native',cache_accounting='native')))

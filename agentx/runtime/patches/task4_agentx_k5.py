"""Compose the tested K5 bindings with AgentX's Peak006 worker."""

from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import sys

from task4_agentx_transient_reserve import AgentXTransientReserveWorkerExtension


ROOT = Path(__file__).resolve().parents[2]
PATCHES = ROOT / "runtime/patches"
REFERENCE_PATCHES = ROOT / "work/syn-c64-gpu0123-20261127/runtime/patches"
REFERENCE_PROFILE = REFERENCE_PATCHES / "k5_context_profile/profile.py"
PROFILE = "task4-agentx-k5-context320k-v1"
EXTENSION = "task4_agentx_k5.AgentXK5WorkerExtension"
SCHEDULER = "task4_agentx_shared_prefill_6144.SharedPrefill6144Scheduler"
PROFILE_SHA256 = "d5104579ff1e70b1c01ffaf8dd24b194f7c668a3fd0a3e2747c7813135a6f4d0"
MANIFEST_SHA256 = "5a8e9b7b957985f5b6b912144865bac2bb3a472844a3e0696513564a8e747fe8"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def bound_source_manifest():
    manifest_path = REFERENCE_PROFILE.with_name("source-manifest.json")
    if digest(REFERENCE_PROFILE) != PROFILE_SHA256 or digest(manifest_path) != MANIFEST_SHA256:
        raise RuntimeError("The tested K5 profile or its source manifest changed")
    manifest = json.loads(manifest_path.read_text())
    files = {}
    for name, expected in manifest["files"].items():
        path = Path(name)
        if path.is_relative_to(REFERENCE_PATCHES):
            relative = path.relative_to(REFERENCE_PATCHES)
            if relative.parts[0] == "cohort_window":
                continue
            path = PATCHES / relative
        if digest(path) != expected:
            raise RuntimeError(f"K5 binding source changed: {path}")
        files[str(path)] = expected
    manifest["files"] = files
    return manifest


def install_profile_bindings():
    manifest = bound_source_manifest()
    spec = importlib.util.spec_from_file_location("_task4_agentx_k5_profile", REFERENCE_PROFILE)
    profile = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(profile)
    profile.PROFILE = PROFILE
    profile.verify_sources = lambda: manifest
    return profile.install_profile_bindings()


class AgentXK5WorkerExtension(AgentXTransientReserveWorkerExtension):
    def init_worker_extension(self):
        config = self.vllm_config
        parallel = config.parallel_config
        compilation = config.compilation_config
        speculation = config.speculative_config
        if (
            os.environ.get("TASK4_RUNTIME") != "1"
            or os.environ.get("TASK3_SPEC_TOKENS") != "5"
            or os.environ.get("TASK4_TRANSIENT_RESERVE_GIB") != "2"
            or parallel.worker_extension_cls != EXTENSION
            or config.scheduler_config.scheduler_cls != SCHEDULER
            or config.model_config.max_model_len != 327680
            or (speculation.method, speculation.num_speculative_tokens) != ("dspark", 5)
            or compilation.cudagraph_mode.name != "FULL_DECODE_ONLY"
            or compilation.max_decode_cudagraph_capture_tokens != 192
        ):
            raise RuntimeError("Unexpected AgentX K5 launch configuration")
        self._task4_agentx_k5 = install_profile_bindings()
        super().init_worker_extension()
        identity = self._task4_indexer_call_cap_activation
        print("[task4-agentx-k5] " + json.dumps({
            **self._task4_agentx_k5,
            "pid": os.getpid(),
            "rank": identity["data_parallel_rank"],
            "generation": os.environ["TASK4_LAUNCH_GENERATION"],
            "retains_indexer_call_cap": identity["active"],
        }, sort_keys=True), file=sys.stderr, flush=True)

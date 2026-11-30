"""Isolated native-PV composition over the byte-pinned AgentX combo-v2 worker."""
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
from types import FunctionType

import task4_agentx_combo_k5 as parent

EXTENSION = "task4_agentx_combo_native_pv.AgentXComboNativePVWorkerExtension"
PARENT_SHA = "e7ecbff26cab771f27718f0b348c4226d323ff43acea1fa33b0dd40d396509ac"
ATTENTION_PINS = {
    "serving.py": "db39f20e6472c00300e683073e64db7ccf7878c08f6993198a5f1223ab79eab6",
    "integration.py": "df12f9c4daad469e0477532d224fda38ec9cec2ad701d111901cc08e6a26c744",
    "manifest.json": "1246d9a1138f10295118ffae8a6246de6cf45774bc7b8e5932556b77c85d9032",
}
GATE = Path("/home/zoujiarui/aiinfra/task4/results/attention-native-load-screen-20261121T080326Z/gate.json")
GATE_SHA = "655809cb7c975629c1e9a65423a4be8807f10dfbbaac69f56b38838719d9c677"


def verify_sources():
    if sha256(Path(parent.__file__).read_bytes()).hexdigest() != PARENT_SHA:
        raise RuntimeError("Combo-v2 worker source drift")
    from task4_attention_second import serving
    root = Path(serving.__file__).resolve().parent
    for relative, digest in ATTENTION_PINS.items():
        if sha256((root / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError("Native PV loader/manifest source drift")
    if sha256(GATE.read_bytes()).hexdigest() != GATE_SHA:
        raise RuntimeError("Native PV GPU gate identity drift")
    return serving


def bound_parent_init():
    original = parent.AgentXComboK5WorkerExtension.init_worker_extension
    if original.__code__.co_names.count("EXTENSION") != 1:
        raise RuntimeError("Combo worker extension anchor drift")
    # The original __class__ closure retains its exact super() chain. Only the
    # advertised extension identity changes for this derived worker.
    return FunctionType(original.__code__, dict(original.__globals__, EXTENSION=EXTENSION),
                        original.__name__, original.__defaults__, original.__closure__)


class AgentXComboNativePVWorkerExtension(parent.AgentXComboK5WorkerExtension):
    def init_worker_extension(self):
        parallel = self.vllm_config.parallel_config
        if (parallel.worker_extension_cls != EXTENSION
                or parallel.tensor_parallel_size != 1
                or parallel.data_parallel_size != 4
                or os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3"
                or os.environ.get("TASK4_ATTENTION_NATIVE_LOAD") != "1"
                or os.environ.get("TASK4_ATTENTION_NATIVE_GATE") != str(GATE)):
            raise RuntimeError("Unexpected native PV combo launch identity")
        serving = verify_sources()
        # Existing native loader rejects already-loaded modules, verifies the
        # full header/source closure and exact historical 12-case GPU evidence.
        state = serving.install()
        bound_parent_init()(self)
        self._task4_native_pv = state
        print("[task4-agentx-combo-native-pv] " + json.dumps({
            **state, "pid": os.getpid(),
            "data_parallel_rank": parallel.data_parallel_rank,
            "combo_worker": EXTENSION,
            "model_correctness": "pending",
            "end_to_end_gain": None,
        }, sort_keys=True), flush=True)

    def task4_attention_native_status(self):
        serving = verify_sources()
        return {**serving.status(), "pid": os.getpid(),
                "data_parallel_rank": self.vllm_config.parallel_config.data_parallel_rank}

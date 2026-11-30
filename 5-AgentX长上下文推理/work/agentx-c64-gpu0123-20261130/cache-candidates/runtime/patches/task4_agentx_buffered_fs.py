"""Use the native buffered filesystem I/O path for the AgentX experiment."""

from hashlib import sha256
from pathlib import Path

from vllm.logger import init_logger
from vllm.v1.kv_offload.tiering.fs import io, manager


logger = init_logger(__name__)
SOURCE_PINS = {
    manager: "dd11778f238311a6cee5cd9cd660996b101fcacf2300e566d0b0ef717428fd8b",
    io: "54c3f222635017fc26b36b33c053eccdfe946f07a714ff8c92b32de1067465c3",
}


class AgentXBufferedFileSystemTierManager(manager.FileSystemTierManager):
    def __init__(self, *, tier_type, **kwargs):
        if tier_type != type(self).__name__:
            raise ValueError("Unexpected AgentX buffered filesystem tier type")
        for module, expected in SOURCE_PINS.items():
            if sha256(Path(module.__file__).read_bytes()).hexdigest() != expected:
                raise RuntimeError(f"Unexpected native filesystem tier source: {module.__file__}")

        # Preserve the existing filesystem metric label used to attribute hits.
        super().__init__(tier_type="fs", **kwargs)
        self._use_o_direct = False
        logger.info("Task4 AgentX shared KV filesystem tier enabled buffered I/O")

"""Use the native tier drop policy when the shared filesystem is low on space."""

import os

from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector, DropStorePolicy


class AgentXFileSystemCapacityDetector(BackpressureDetector):
    def __init__(self, *, root_dir, min_free_bytes, policy=None):
        super().__init__(policy=policy or DropStorePolicy())
        if not os.path.isabs(root_dir) or type(min_free_bytes) is not int or min_free_bytes <= 0:
            raise ValueError("Expected an absolute cache path and a positive free-space reserve")
        self.root_dir = root_dir
        self.min_free_bytes = min_free_bytes

    def on_store_completed(self, elapsed_s, num_bytes):
        pass

    def is_under_pressure(self):
        try:
            space = os.statvfs(self.root_dir)
        except OSError:
            return True
        return space.f_bavail * space.f_frsize <= self.min_free_bytes or space.f_favail == 0

    def reset(self):
        self.policy.reset()

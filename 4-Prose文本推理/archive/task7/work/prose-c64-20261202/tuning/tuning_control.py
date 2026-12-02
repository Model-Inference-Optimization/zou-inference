"""Standard-library-only controls for the task-local Prose scheduler."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


class ControlError(ValueError):
    """A control epoch could not be validated or durably recorded."""


@dataclass(frozen=True)
class Settings:
    interval: int
    token_budget: int
    long_prefill_threshold: int
    cache_window: int


_RANGES = {
    "interval": (1, 16),
    "token_budget": (512, 8192),
    "long_prefill_threshold": (0, 8192),
    "cache_window": (0, 64),
}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ControlError(f"duplicate control key: {key}")
        result[key] = value
    return result


def parse_settings(raw: bytes) -> Settings:
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (ValueError, UnicodeError) as error:
        raise ControlError(f"invalid scheduler control JSON: {error}") from error
    if not isinstance(value, dict) or set(value) != set(_RANGES):
        raise ControlError("control must contain exactly: " + ", ".join(_RANGES))
    for key, (lower, upper) in _RANGES.items():
        number = value[key]
        if type(number) is not int or not lower <= number <= upper:
            raise ControlError(f"{key} must be an integer in [{lower}, {upper}]")
    return Settings(**value)


def scheduler_is_idle(scheduler: object) -> bool:
    """Include queues, streaming sessions, and delayed connector cleanup."""
    if scheduler.get_request_counts() != (0, 0):
        return False
    if scheduler.requests:
        return False
    if getattr(scheduler, "_prose_pending_outputs", None):
        return False
    # finished_req_ids alone is just a completion notification. Actual delayed
    # cleanup still has a requests entry; GPU batches have the explicit fence.
    # Treating notifications as active could miss the next first-arrival epoch.
    for name in ("connector", "ec_connector"):
        connector = getattr(scheduler, name, None)
        if connector is not None and connector.has_pending_push_work():
            return False
    return True


class IdleControl:
    """Commit a control file only at a verified idle boundary.

    While active, do not read/parse the file at all. A malformed pending epoch
    therefore cannot interrupt or change an already accepted job.
    """

    def __init__(self, scheduler: object, control_path: str | None) -> None:
        self.path = Path(control_path).expanduser().resolve() if control_path else None
        self.original = Settings(
            scheduler.local_prefill_interval,
            scheduler.max_num_scheduled_tokens,
            scheduler.scheduler_config.long_prefill_token_threshold,
            scheduler.cache_aware_window,
        )
        self.applied = self.original
        self.applied_digest: str | None = None
        self.epoch = 0

    def apply_if_idle(self, scheduler: object) -> bool:
        if self.path is None or not scheduler_is_idle(scheduler):
            return False
        try:
            raw = self.path.read_bytes()
        except OSError as error:
            raise ControlError(f"cannot read scheduler control: {self.path}") from error
        digest = hashlib.sha256(raw).hexdigest()
        if digest == self.applied_digest:
            return False
        settings = parse_settings(raw)
        if settings.token_budget > scheduler.scheduler_config.max_num_batched_tokens:
            raise ControlError("token_budget exceeds the runner's fixed token capacity")
        if settings.cache_window:
            policy = scheduler.policy
            policy_name = getattr(policy, "name", str(policy)).lower()
            if policy_name != "fcfs" or not scheduler.cache_config.enable_prefix_caching:
                raise ControlError("cache_window requires FCFS and prefix caching")

        # Persist before mutating settings: record I/O failure rejects the next
        # first request and cannot silently run it under an unrecorded config.
        self._record(settings, digest, scheduler)
        scheduler.local_prefill_interval = settings.interval
        scheduler.max_num_scheduled_tokens = settings.token_budget
        scheduler.scheduler_config.long_prefill_token_threshold = (
            settings.long_prefill_threshold
        )
        scheduler.cache_aware_window = settings.cache_window
        self.applied = settings
        self.applied_digest = digest
        self.epoch += 1
        return True

    def _record(self, settings: Settings, digest: str, scheduler: object) -> None:
        assert self.path is not None
        record = {
            "epoch": self.epoch + 1,
            "applied_at": datetime.now(timezone.utc).isoformat(),
            "pid": os.getpid(),
            "control_sha256": digest,
            "settings": asdict(settings),
            "original_settings": asdict(self.original),
            "scheduler_step": scheduler.current_step,
            "num_executed_steps": scheduler.num_executed_steps,
            "runner_max_num_batched_tokens": (
                scheduler.scheduler_config.max_num_batched_tokens
            ),
        }
        # Root changes epochs with an atomic replacement. This sidecar belongs
        # to the epoch file itself and is safe to copy into each result folder.
        destination = self.path.with_name(self.path.name + ".applied.json")
        # One atomic authoritative record avoids a multi-file partial commit.
        # The caller copies this into each run's result folder before editing
        # the next epoch; it can also use a unique control path per service.
        self._write_record(destination, record)

    @staticmethod
    def _write_record(destination: Path, record: dict[str, object]) -> None:
        temporary: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=destination.parent,
                prefix=destination.name + ".", suffix=".tmp", delete=False,
            ) as stream:
                temporary = stream.name
                json.dump(record, stream, indent=2, sort_keys=True)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except OSError as error:
            raise ControlError(f"cannot record scheduler control: {destination}") from error
        finally:
            if temporary is not None:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass

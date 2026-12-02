"""Task3 diagnostic and fail-closed DSpark aux contract for target DBO.

The target's MTP residual scratch is overwritten from row zero by each DBO
microbatch. DSpark must use its merged target-layer aux features, so falling
back to this scratch cannot reproduce correct DSpark inputs. This guard refuses
that fallback before the drafter copies/uses any context features.
"""
from __future__ import annotations

from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

EXPECTED_SHA256 = {
    "dflash": "b731b09c92b93063d89851a997e1de70e51d512bc40b2a4dd68274a3a999e187",
    "dspark": "97bcfaa655c6d4a5ecdfb17ab87b80547e8216b9d15a91c341798ebbb558f146",
}
_ORIGINAL = None
_TENSOR_TYPE = None


def _validate_aux(instance, input_batch, aux, *, dummy_run=False):
    required = int(input_batch.num_tokens)
    valid_container = isinstance(aux, (tuple, list)) and len(aux) > 0
    if not valid_container:
        raise RuntimeError(
            "task3 DSpark+DBO requires nonempty merged target auxiliary hidden states; "
            "MTP scratch is overwritten per microbatch and is not a valid fallback. "
            "Check target aux-layer setup and the task3 recursive-merge overlay."
        )
    for index, item in enumerate(aux):
        if not isinstance(item, _TENSOR_TYPE) or item.ndim != 2 or item.shape[0] < required:
            shape = getattr(item, "shape", None)
            raise RuntimeError(
                f"task3 DSpark+DBO aux[{index}] has shape {shape}; "
                f"expected a tensor with at least {required} token rows"
            )
        if item.shape[0] != aux[0].shape[0]:
            raise RuntimeError("task3 DSpark+DBO auxiliary target layers have different token counts")
    widths = [int(item.shape[1]) for item in aux]
    phases = instance.__dict__.setdefault("_task3_aux_diagnostic_phases", set())
    phase = bool(dummy_run)
    if phase not in phases:
        phases.add(phase)
        print("[task3-dspark-aux] " + json.dumps({
            "rank": os.environ.get("RANK"),
            "local_rank": os.environ.get("LOCAL_RANK"),
            "dummy_run": phase, "target_tokens": required,
            "aux_layers": len(aux), "aux_rows": [int(item.shape[0]) for item in aux],
            "aux_widths": widths, "mtp_fallback_allowed": False,
        }), file=sys.stderr, flush=True)


def install():
    global _ORIGINAL, _TENSOR_TYPE
    if _ORIGINAL is not None:
        return dict(EXPECTED_SHA256)
    import torch
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as dflash
    from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark
    for name, module in (("dflash", dflash), ("dspark", dspark)):
        actual = sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != EXPECTED_SHA256[name]:
            raise RuntimeError(f"task3 DSpark aux guard {name} source changed: {actual}")
    original = dspark.DSparkSpeculator.propose
    if original is not dflash.DFlashSpeculator.propose:
        raise RuntimeError("task3 DSpark propose already has another override")
    _TENSOR_TYPE = torch.Tensor

    @wraps(original)
    def guarded(self, *args, **kwargs):
        parallel = self.vllm_config.parallel_config
        if parallel.use_ubatching:
            batch = args[0] if args else kwargs["input_batch"]
            aux = args[4] if len(args) > 4 else kwargs.get("aux_hidden_states")
            # dummy_run is argument 12 after self in the upstream signature.
            dummy = args[12] if len(args) > 12 else kwargs.get("dummy_run", False)
            _validate_aux(self, batch, aux, dummy_run=dummy)
        return original(self, *args, **kwargs)

    dspark.DSparkSpeculator.propose = guarded
    _ORIGINAL = original
    return dict(EXPECTED_SHA256)


def install_from_env():
    if os.environ.get("TASK3_DSPARK_AUX_GUARD") == "1":
        return install()
    return None

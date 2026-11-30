"""Task3-only repair for nested DeepSeek/DSpark DBO model outputs.

Import is inert. install() patches process-local Python functions only.
"""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
from types import SimpleNamespace

EXPECTED_SHA256 = {
    "v2": "995238da91dcb34ff7a0ad5ac5883f2bb4b5d6edddaa6bed8d0f1966166378c4",
    "v1": "4920b0a8687a2b04a9e26e98920bc5d8123c0d0d8eae94d9d06fecf0b70fe3f6",
}
_BINDINGS = None
_INSTALLED = set()


def merge_outputs(outputs):
    """Concatenate token tensors while preserving nested output structure.

    DeepSeek V4 returns (hidden_states, [aux_layer0, aux_layer1, ...]).
    Concatenate matching layers across microbatches along token dimension 0;
    never concatenate the auxiliary *layers* along that axis.
    """
    if not outputs:
        raise ValueError("cannot merge an empty microbatch output sequence")
    first = outputs[0]
    bindings = _BINDINGS
    if isinstance(first, bindings.torch.Tensor):
        if not all(isinstance(item, bindings.torch.Tensor) for item in outputs):
            raise TypeError("microbatch output leaf types differ")
        return bindings.torch.cat(outputs, dim=0)
    if isinstance(first, bindings.IntermediateTensors):
        keys = tuple(first.tensors)
        for item in outputs:
            if not isinstance(item, bindings.IntermediateTensors) or set(item.tensors) != set(keys):
                raise ValueError("microbatch IntermediateTensors keys differ")
        return bindings.IntermediateTensors({
            key: merge_outputs([item.tensors[key] for item in outputs]) for key in keys
        })
    if isinstance(first, (tuple, list)):
        for item in outputs:
            if type(item) is not type(first) or len(item) != len(first):
                raise ValueError("microbatch nested output structure/length differs")
        values = [merge_outputs([item[index] for item in outputs]) for index in range(len(first))]
        return tuple(values) if isinstance(first, tuple) else values
    if first is None and all(item is None for item in outputs):
        return None
    raise TypeError(f"unsupported microbatch output leaf: {type(first).__name__}")


def install(*, include_v1=False):
    """Install V2 merge; optionally repair the same nesting issue in V1."""
    global _BINDINGS
    import torch
    from vllm.sequence import IntermediateTensors
    from vllm.v1.worker.gpu import ubatch_utils

    targets = [("v2", ubatch_utils, "merge_ubatch_outputs")]
    if include_v1:
        from vllm.v1.worker import gpu_ubatch_wrapper
        targets.append(("v1", gpu_ubatch_wrapper, "_cat_ubatch_outputs"))
    # Validate every target before mutating any, so mixed versions fail closed.
    for name, module, attr in targets:
        if name in _INSTALLED:
            continue
        actual = sha256(Path(module.__file__).read_bytes()).hexdigest()
        if actual != EXPECTED_SHA256[name]:
            raise RuntimeError(f"task3 recursive merge {name} source changed: {actual}")
        existing = getattr(module, attr)
        if existing.__module__ != module.__name__:
            raise RuntimeError(f"task3 recursive merge {name} target already patched")
    _BINDINGS = SimpleNamespace(torch=torch, IntermediateTensors=IntermediateTensors)
    for name, module, attr in targets:
        if name not in _INSTALLED:
            setattr(module, attr, merge_outputs)
            _INSTALLED.add(name)
    return {name: EXPECTED_SHA256[name] for name in sorted(_INSTALLED)}


def install_from_env():
    if os.environ.get("TASK3_DBO_RECURSIVE_MERGE") != "1":
        return None
    return install(include_v1=os.environ.get("TASK3_DBO_RECURSIVE_MERGE_V1") == "1")

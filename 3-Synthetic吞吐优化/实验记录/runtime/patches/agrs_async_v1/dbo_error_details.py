"""Task3-only DBO failure visibility; import is inert and has no GPU effects.

The V2 runner records every microbatch exception, then reports only the smallest
microbatch ID. That can hide an earlier peer failure behind a later tail error.
This opt-in overlay preserves each original exception and reports all of them.
It does not change scheduling, attention metadata, callbacks, or success output.
"""
from __future__ import annotations

import ast
from hashlib import sha256
import inspect
import linecache
from pathlib import Path
import textwrap


EXPECTED_SOURCE_SHA256 = "995238da91dcb34ff7a0ad5ac5883f2bb4b5d6edddaa6bed8d0f1966166378c4"
_installed = False


def rewrite_runner(source: str) -> str:
    source = textwrap.dedent(source)
    record_old = "            errors[ubatch_context.id] = e"
    record_new = (
        "            e.add_note(f'task3 microbatch={ubatch_context.id}, capture={for_capture}')\n"
        "            errors[ubatch_context.id] = e\n"
        "            logger.exception('Task3 DBO microbatch %d failed (capture=%s)',\n"
        "                             ubatch_context.id, for_capture)"
    )
    finish_old = (
        "            failed = min(errors)\n"
        "            raise RuntimeError(\n"
        "                f\"Microbatch {failed} of {self.num_ubatches} failed\"\n"
        "            ) from errors[failed]"
    )
    finish_new = (
        "            raise BaseExceptionGroup(\n"
        "                'Task3 DBO microbatch failures in recorded order',\n"
        "                list(errors.values()),\n"
        "            )"
    )
    for before, after in ((record_old, record_new), (finish_old, finish_new)):
        if source.count(before) != 1:
            raise RuntimeError("task3 DBO error-details source anchor mismatch")
        source = source.replace(before, after, 1)
    ast.parse(source)
    return source


def install() -> dict[str, str]:
    """Call explicitly in a new task3 worker before constructing its model."""
    global _installed
    from vllm.v1.worker.gpu import ubatch_utils as ub

    actual = sha256(Path(ub.__file__).read_bytes()).hexdigest()
    if actual != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(f"task3 DBO error-details source changed: {actual}")
    if _installed:
        return {"ubatch_utils": actual}
    current = ub.UBatchRunner.begin_capturable_run
    if current.__module__ != ub.__name__:
        raise RuntimeError("task3 DBO runner is already patched by another overlay")
    source = "from __future__ import annotations\n" + rewrite_runner(inspect.getsource(current))
    filename = str(Path(__file__).with_name("<dbo_error_details_runner>"))
    linecache.cache[filename] = (len(source), None, source.splitlines(keepends=True), filename)
    staged = {}
    exec(compile(source, filename, "exec", dont_inherit=True), ub.__dict__, staged)
    replacement = staged["begin_capturable_run"]
    replacement._task3_error_details = True
    ub.UBatchRunner.begin_capturable_run = replacement
    _installed = True
    return {"ubatch_utils": actual}

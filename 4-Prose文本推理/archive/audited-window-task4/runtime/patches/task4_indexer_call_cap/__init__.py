"""Inactive task4 indexer call-cap candidate; import is side-effect free."""

from .indexer_call_cap import (
    CAP_BYTES,
    SOURCE_PINS,
    aligned_key_columns,
    capped_rows,
    install,
    uninstall_for_tests,
    verify_source_pin,
)

__all__ = [
    "CAP_BYTES",
    "SOURCE_PINS",
    "aligned_key_columns",
    "capped_rows",
    "install",
    "uninstall_for_tests",
    "verify_source_pin",
]

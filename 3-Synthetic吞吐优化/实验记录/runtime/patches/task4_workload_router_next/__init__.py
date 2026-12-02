"""Inactive, context-weighted request placement; no import-time patching."""
from .routing import WorkloadRouter, install, install_on
__all__ = ["WorkloadRouter", "install", "install_on"]

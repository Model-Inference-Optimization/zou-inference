"""Inactive, explicit, process-local SM120 varlen overlay for task3.

No torch/vLLM import or patch occurs when this module is imported.
"""
from __future__ import annotations
import ast
import __future__
import functools
import hashlib
from pathlib import Path
from typing import Any
MARKER = 'TASK3_SM120_VARLEN_EP0_K3_PROCESS_OVERLAY_V1'
BUILDER = 'DeepseekV32IndexerMetadataBuilder'
INDEXER = 'v1/attention/backends/mla/indexer.py'
SOURCE_BEFORE = '            decode_indices = None\n            if self.supports_varlen:\n'
SOURCE_AFTER = "            decode_indices = None\n            if self.supports_varlen and num_decode_tokens == 0:\n                # TASK3_SM120_VARLEN_EP0_K3_PROCESS_OVERLAY_V1\n                # Match sparse_attn_indexer's existing one-row dummy Q.\n                seq_lens = self.decode_seq_lens_buffer[:1]\n                seq_lens.zero_()\n                block_table = self.expanded_block_table_buffer[:1]\n                block_table.zero_()\n                decode_lens = self.decode_lens_buffer[:1]\n                decode_lens.fill_(1)\n                decode_indices = self.decode_indices_buffer[:1]\n                decode_indices.fill_(num_decodes)\n                self.per_req_decode_lens_buffer[:num_decodes].zero_()\n                requires_padding = False\n            elif self.supports_varlen:\n"

def patched_build_ast(source: str) -> ast.Module:
    """Extract only the reviewed build method; never execute the whole module."""
    tree = ast.parse(source)
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == BUILDER]
    if len(classes) != 1:
        raise RuntimeError('expected exactly one indexer builder')
    methods = [n for n in classes[0].body if isinstance(n, ast.FunctionDef) and n.name == 'build']
    if len(methods) != 1 or methods[0].decorator_list:
        raise RuntimeError('expected one undecorated indexer build method')
    node = methods[0]
    import textwrap
    function_source = '\n'.join(source.splitlines()[node.lineno - 1:node.end_lineno]) + '\n'
    if function_source.count(SOURCE_BEFORE) != 1 or MARKER in function_source:
        raise RuntimeError('expected one unmodified varlen branch inside build')
    function_source = textwrap.dedent(function_source.replace(SOURCE_BEFORE, SOURCE_AFTER, 1))
    result = ast.parse(function_source)
    for item in ast.walk(result):
        if isinstance(item, ast.Name) and item.id in ('super', '__class__'):
            raise RuntimeError('build unexpectedly requires a class closure')
    return result

def compile_patched_build(source: str, original: Any, filename: str) -> Any:
    if original.__closure__:
        raise RuntimeError('build has an unexpected closure')
    tree = patched_build_ast(source)
    namespace = {}
    compiled = compile(tree, filename, 'exec', flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(compiled, original.__globals__, namespace)
    replacement = namespace['build']
    if (replacement.__code__.co_argcount, replacement.__code__.co_kwonlyargcount) != (original.__code__.co_argcount, original.__code__.co_kwonlyargcount):
        raise RuntimeError('build argument contract changed')
    functools.update_wrapper(replacement, original)
    return replacement

def validate_worker_hook(worker: Any) -> dict[str, Any]:
    """Reject late installation after model load or metadata/graph construction."""
    runner = getattr(worker, 'model_runner', None)
    device = getattr(worker, 'device', None)
    if runner is None or getattr(device, 'type', None) != 'cuda':
        raise RuntimeError('task3 varlen hook requires the initialized CUDA worker')
    if getattr(worker, 'vllm_config', None) is None:
        raise RuntimeError('task3 varlen hook requires the worker configuration')
    if getattr(runner, 'model', None) is not None or getattr(runner, 'model_state', None) is not None:
        raise RuntimeError('task3 varlen hook must run before model loading')
    if getattr(runner, 'attn_groups', None) or getattr(runner, 'cudagraph_manager', None) is not None:
        raise RuntimeError('task3 varlen hook must run before metadata builders and graph capture')
    return {'phase': 'post_device_init_pre_model_load', 'runner': type(runner).__module__ + '.' + type(runner).__qualname__, 'rank': getattr(worker, 'rank', None)}

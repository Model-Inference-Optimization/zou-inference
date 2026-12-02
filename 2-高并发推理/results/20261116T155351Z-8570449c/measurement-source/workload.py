#!/usr/bin/env python3
"""Deterministic task3 workload construction.

synthetic-token-ids-v1 is an engineering workload, not a reconstruction of the
undisclosed external token distribution. The first 256-token block is unique
for every history; later blocks may share values but cannot share a complete
prefix-cache chain because their predecessor hash differs.
"""

from __future__ import annotations

import hashlib
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class WorkloadShape:
    histories: int
    prefix_tokens: int
    new_tokens: int
    output_tokens: int
    formal_requests: int
    max_inflight: int
    seed: int
    branch_offset: int = 0
    profile: str = "synthetic-token-ids-v1"
    corpus_path: Path | None = None

    @classmethod
    def from_contract(cls, path: Path) -> "WorkloadShape":
        contract = json.loads(path.read_text())
        workload = contract["workload"]
        sampling = workload["sampling"]
        return cls(
            histories=workload["independent_histories"],
            prefix_tokens=workload["reused_prefix_tokens_per_request"],
            new_tokens=workload["new_input_tokens_per_request"],
            output_tokens=workload["output_tokens_per_request"],
            formal_requests=workload["formal_requests"],
            max_inflight=workload["max_inflight_requests"],
            seed=sampling["seed"],
            profile=workload.get("content_profile", {}).get("profile", PROFILE),
            corpus_path=(
                Path(workload["content_profile"]["corpus_path"])
                if workload.get("content_profile", {}).get("corpus_path")
                else None
            ),
        )


PROFILE = "synthetic-token-ids-v1"
SWE_PROFILE = "swebench-huang-c128-v1"
TOKEN_MIN = 1000
TOKEN_SPAN = 7000
CACHE_BLOCK_TOKENS = 256
# One branch token makes the semantic replay checkpoint exactly the reused prefix.
# A longer warmup can preserve a different SWA boundary in native host offload.
WARMUP_BRANCH_TOKENS = 1


def _token(value: int) -> int:
    return TOKEN_MIN + (value % TOKEN_SPAN)


def load_corpus(shape: WorkloadShape) -> list[dict] | None:
    """Load and validate a task3-owned real-token workload corpus."""
    if shape.profile == PROFILE:
        return None
    if shape.profile != SWE_PROFILE:
        raise ValueError(f"unsupported task3 workload profile: {shape.profile}")
    if shape.corpus_path is None or not shape.corpus_path.is_file():
        raise FileNotFoundError(f"workload corpus is missing: {shape.corpus_path}")
    rows = [
        json.loads(line)
        for line in shape.corpus_path.read_text().splitlines()
        if line.strip()
    ]
    if len(rows) != shape.histories:
        raise ValueError(f"corpus has {len(rows)} histories; expected {shape.histories}")
    for history_id, row in enumerate(rows):
        if row.get("history_id") != history_id:
            raise ValueError(f"corpus history order mismatch at {history_id}")
        ids = row.get("prompt_token_ids")
        expected = shape.prefix_tokens + shape.new_tokens
        if not isinstance(ids, list) or len(ids) != expected:
            raise ValueError(f"corpus history {history_id} has the wrong token count")
        if row.get("prompt_tokens") != len(ids):
            raise ValueError(f"corpus history {history_id} token count metadata mismatch")
        if row.get("prompt_token_sha256") != token_hash(ids):
            raise ValueError(f"corpus history {history_id} token hash mismatch")
    return rows


def prefix_tokens(
    history_id: int, length: int, corpus: list[dict] | None = None
) -> list[int]:
    if history_id < 0:
        raise ValueError("history_id must be non-negative")
    if length < CACHE_BLOCK_TOKENS:
        raise ValueError("prefix must contain at least one cache block")
    if corpus is not None:
        if history_id >= len(corpus):
            raise IndexError(history_id)
        return list(corpus[history_id]["prompt_token_ids"][:length])
    unique_block = [
        _token(history_id * 263 + position * 17 + 19)
        for position in range(CACHE_BLOCK_TOKENS)
    ]
    common_tail = [
        _token(position * 29 + 101)
        for position in range(length - CACHE_BLOCK_TOKENS)
    ]
    return unique_block + common_tail


def branch_tokens(
    history_id: int,
    branch_id: int,
    length: int,
    corpus: list[dict] | None = None,
) -> list[int]:
    if branch_id < 0:
        raise ValueError("branch_id must be non-negative")
    if corpus is not None:
        if not corpus:
            raise ValueError("corpus is empty")
        source = corpus[(history_id + branch_id) % len(corpus)]["prompt_token_ids"]
        if length > len(source):
            raise ValueError("corpus branch is shorter than requested")
        return list(source[-length:])
    return [
        _token(history_id * 4099 + branch_id * 811 + position * 37 + 503)
        for position in range(length)
    ]


def warmup_prompt(
    shape: WorkloadShape, history_id: int, corpus: list[dict] | None = None
) -> list[int]:
    return prefix_tokens(history_id, shape.prefix_tokens, corpus) + branch_tokens(
        history_id, shape.branch_offset, WARMUP_BRANCH_TOKENS, corpus
    )


def formal_prompt(
    shape: WorkloadShape,
    history_id: int,
    request_ordinal: int,
    corpus: list[dict] | None = None,
) -> list[int]:
    if request_ordinal not in (0, 1):
        raise ValueError("request_ordinal must be 0 or 1")
    return prefix_tokens(history_id, shape.prefix_tokens, corpus) + branch_tokens(
        history_id,
        shape.branch_offset + request_ordinal + 1,
        shape.new_tokens,
        corpus,
    )


def token_hash(tokens: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(struct.pack("<I", token))
    return digest.hexdigest()


def history_manifest(
    shape: WorkloadShape,
    history_id: int,
    dp_size: int,
    corpus: list[dict] | None = None,
) -> dict:
    prefix = prefix_tokens(history_id, shape.prefix_tokens, corpus)
    warmup = prefix + branch_tokens(
        history_id, shape.branch_offset, WARMUP_BRANCH_TOKENS, corpus
    )
    formal = [
        prefix
        + branch_tokens(
            history_id,
            shape.branch_offset + ordinal + 1,
            shape.new_tokens,
            corpus,
        )
        for ordinal in (0, 1)
    ]
    return {
        "history_id": history_id,
        "dp_rank": history_id % dp_size,
        "profile": shape.profile,
        "first_block_sha256": token_hash(prefix[:CACHE_BLOCK_TOKENS]),
        "prefix_sha256": token_hash(prefix),
        "warmup_prompt_tokens": len(warmup),
        "warmup_prompt_sha256": token_hash(warmup),
        "formal_prompt_tokens": [len(tokens) for tokens in formal],
        "formal_prompt_sha256": [token_hash(tokens) for tokens in formal],
    }


def build_manifest(
    shape: WorkloadShape,
    dp_size: int,
    corpus: list[dict] | None = None,
) -> dict:
    histories = [
        history_manifest(shape, history_id, dp_size, corpus)
        for history_id in range(shape.histories)
    ]
    first_blocks = {item["first_block_sha256"] for item in histories}
    if len(first_blocks) != shape.histories:
        raise RuntimeError("history first blocks are not unique")
    return {
        "schema_version": 1,
        "profile": shape.profile,
        "comparison_scope": "task3_engineering_only",
        "external_content_distribution_reconstructed": False,
        "external_exact_128_histories_verified": False,
        "corpus_path": str(shape.corpus_path) if shape.corpus_path else None,
        "dp_size": dp_size,
        "shape": {key: str(value) if isinstance(value, Path) else value for key, value in shape.__dict__.items()},
        "histories": histories,
    }

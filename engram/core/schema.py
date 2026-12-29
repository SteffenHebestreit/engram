"""Backend-neutral vector-index schema signature + startup guard.

The vector indexes in every Store backend (neo4j / pgvector / engramdb) are built
against a specific embedding model + dimension, the active channel set, and a few
geometry-affecting flags (passage instruction, Contextual Retrieval). If that
config later changes, the existing indexes no longer match how new content would be
embedded/stored, so serving against them silently returns wrong results.

`schema_signature()` hashes that config into a stable id; `schema_guard_decision()`
compares the stored id to the current one at startup. Both live here — not inside a
single backend — so all three stores share one guard (pgvector previously imported
the neo4j `graph` module just to borrow this).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from itertools import combinations
from typing import Any

from .channels import resolve_vector_channels

SCHEMA_MISMATCH_MSG = (
    "vector index schema signature mismatch: the existing indexes were built "
    "for a different embedding model, dimension, or channel set. Re-ingest "
    "after wiping the store (e.g. docker compose down -v), or set "
    "SCHEMA_GUARD_MODE=warn/off to override."
)


# (index, property) of the built-in channels a store may hold without using them
_OPTIONAL_CHANNELS = (
    ("chunk_summary_idx", "summary_embedding"),
    ("chunk_keywords_idx", "keywords_embedding"),
)


def schema_signature(settings: Any) -> str:
    """Stable hash of the config that the vector indexes were built against.

    Covers the embedding model + dimension and the (index, property) of each
    channel. A change here means existing indexes no longer match how new
    content would be embedded/stored, so serving against them silently returns
    wrong results.
    """
    return _signature(settings, _active_channels(settings))


def wider_signatures(settings: Any) -> set[str]:
    """Signatures of the stores that hold the summary and/or keywords vectors on top
    of what this config uses.

    Such a store can be opened as it is: every vector the search reads is there, the
    others are left alone. (Not the other way round: a chunk without a vector would
    be missing from its channel.) So a store from before 0.14, when all three
    channels were the default, needs no new ingest.
    """
    active = _active_channels(settings)
    unused = [c for c in _OPTIONAL_CHANNELS if c not in active]
    return {
        _signature(settings, [*active, *more])
        for count in range(1, len(unused) + 1)
        for more in combinations(unused, count)
    }


def _active_channels(settings: Any) -> list[tuple[str, str]]:
    return [(c.index, c.embedding_prop) for c in resolve_vector_channels(settings)]


def _signature(settings: Any, channels: list[tuple[str, str]]) -> str:
    payload = {
        "embedding_model": settings.embedding_model,
        "embedding_dim": int(settings.embedding_dim),
        "similarity": "cosine",
        "channels": sorted(channels),
    }
    # the passage-side instruction changes the stored geometry, so a change must
    # invalidate existing indexes (the query side is query-time only). Added only
    # when set, so turning the default-empty case on/off stays backward-compatible
    # — an existing store's signature is unchanged until a passage instruction is
    # actually configured.
    if settings.passage_instruction:
        payload["passage_instruction"] = settings.passage_instruction
    # Contextual Retrieval prepends an LLM-written context to each chunk before
    # embedding, so the stored content vectors differ; toggling it must invalidate
    # existing indexes. Added only when enabled, so the default case is unchanged.
    if getattr(settings, "contextual_retrieval_enabled", False):
        payload["contextual_retrieval"] = True
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def schema_guard_decision(
    stored: str | None, current: str, mode: str, wider: Collection[str] = ()
) -> str | None:
    """Resolve the startup guard. Returns None when fine (first run, match, or one of
    the `wider_signatures`), "warn"/"off" on an overridden mismatch, and raises in
    "error" mode."""
    if stored is None or stored == current or stored in wider:
        return None
    if mode == "error":
        raise RuntimeError(SCHEMA_MISMATCH_MSG)
    return "warn" if mode == "warn" else "off"

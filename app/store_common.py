"""Backend-neutral helpers shared by the three Store backends.

The neo4j / pgvector / engramdb backends implement one Store protocol with
deliberately different internals (Cypher vs SQL vs numpy — that difference is
their performance identity and must not be merged). What IS shared here is the
small set of semantics that must be byte-identical across backends, where
duplication has already produced real bugs:

- the reuse-record shape `fetch_document_chunks` feeds back into ingest (the
  context-on-reuse bug had to be fixed in three places),
- the reference-counting rule for `remove_document_source` (engramdb drifted:
  it deleted an already-unreferenced document when asked to remove a source it
  never had, and returned `deleted_chunks: None` instead of 0),
- the tenant over-fetch arithmetic (engramdb's ANN path hardcoded `k * 8`,
  silently ignoring `TENANT_OVERFETCH`),
- sparse-weight coercion and the two sanitizer whitelists.

Row *shapes* that live inside Cypher RETURN / SQL SELECT stay in the backends;
their parity is pinned by tests/test_store_contract.py instead of shared code.
"""

from __future__ import annotations

import json
import re
from typing import Any, Mapping

_IDENTIFIER_RE = re.compile(r"[^A-Za-z0-9_]")


def sanitize_identifier(value: str, kind: str = "identifier") -> str:
    """Whitelist a value for safe interpolation into query text.

    Cypher labels/relationship types and SQL column names cannot travel as query
    parameters, so the (trusted-config or structured-ingest) values are reduced
    to `[A-Za-z0-9_]` before interpolation. One audited whitelist for both.
    """
    cleaned = _IDENTIFIER_RE.sub("", value or "")
    if not cleaned:
        raise ValueError(f"invalid {kind}: {value!r}")
    return cleaned


def sanitize_fulltext_query(query: str) -> str:
    """Strip query-syntax characters (Lucene operators, tsquery syntax) so user
    input is treated as plain terms by the fulltext engine."""
    return re.sub(r"[^\w\s]", " ", query).strip()


def coerce_sparse_weights(raw: Any) -> dict[str, float] | None:
    """Normalize a stored sparse term-weight value into `{token: weight}`.

    Accepts whatever the backend stores — a JSON string (neo4j property), a
    Mapping (pgvector JSONB / engramdb in-memory dict), or None — and returns a
    float-coerced dict, or None for falsy/malformed input (sparse is an optional
    signal; a bad value must never break a read).
    """
    if not raw:
        return None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            return None
    if not isinstance(raw, Mapping):
        return None
    try:
        return {str(k): float(v) for k, v in raw.items()}
    except (TypeError, ValueError):
        return None


def reuse_chunk_record(
    *,
    text: str,
    summary: Any,
    keywords: Any,
    context: Any,
    embedding_props: list[str],
    embeddings: Mapping[str, Any],
    sparse_weights: Any,
) -> dict[str, Any]:
    """The canonical record `fetch_document_chunks` returns for incremental
    re-ingest (reuse of unchanged chunks).

    One builder for all three backends so the shape cannot drift per backend —
    this is the exact seam the context-on-reuse bug hit (the `context` key had
    to be added in three places). Keyword-only parameters make a backend that
    forgets a newly added field fail loudly with a TypeError instead of
    silently dropping it. Missing embedding props map to None uniformly.
    """
    return {
        "text": text,
        "summary": summary,
        "keywords": keywords,
        "context": context or "",
        "embeddings": {p: embeddings.get(p) for p in embedding_props},
        "sparse_weights": coerce_sparse_weights(sparse_weights),
    }


def source_removal_outcome(
    sources: list[str] | None, source: str
) -> tuple[list[str], bool]:
    """Apply one source removal to a document's source list.

    Returns `(remaining_sources, was_present)` — the inputs to the shared
    reference-counting rule below.
    """
    current = list(sources or [])
    return [s for s in current if s != source], source in current


def should_delete_document(remaining: list[str], was_present: bool) -> bool:
    """The reference-counting rule: tear a document down only when the removed
    source was actually referenced AND it was the last reference. Removing a
    source a document never had must NOT delete an already-unreferenced doc."""
    return was_present and not remaining


def removal_kept(remaining: list[str]) -> dict[str, Any]:
    """`remove_document_source` result when the document is kept."""
    return {"deleted": False, "remaining_sources": remaining, "deleted_chunks": 0}


def removal_deleted(deleted_chunks: int | None) -> dict[str, Any]:
    """`remove_document_source` result when the last reference was removed."""
    return {
        "deleted": True,
        "remaining_sources": [],
        "deleted_chunks": deleted_chunks or 0,
    }


def tenant_scopes(tenant_id: str | list[str] | None) -> list[str] | None:
    """Normalize a read-side tenant/scope spec into a scope list (None = unscoped).

    Multi-agent scopes (B3): a chunk is written with ONE `tenant_id` stamp, but a
    read may span a SET of scopes — e.g. an agent's private scope plus its swarm's
    shared scope: `["swarm1:alice", "swarm1:shared"]`. The filter stays a plain
    set-membership test (`tenant_id IN scopes`), the same equality class that
    earned the 0%-leakage guarantee — deliberately NOT a policy engine. Which
    scopes a caller may read is the caller/orchestrator's decision; engram does
    not hold an auth model (same trust contract as single-tenant reads).

    A bare string is one scope; an empty list normalizes to None (unscoped).
    """
    if tenant_id is None:
        return None
    if isinstance(tenant_id, str):
        return [tenant_id]
    return list(tenant_id) or None


def tenant_fetch_k(
    k: int, tenant_id: str | list[str] | None, overfetch: int, cap: int | None = None
) -> int:
    """How many candidates to pull from an index before the tenant filter.

    Vector/fulltext indexes return their top-k BEFORE the tenant predicate, so a
    filtered query over-fetches `overfetch * k` and keeps the tenant's k.
    Untenanted queries fetch exactly k. The `max(1, overfetch)` clamp keeps a
    misconfigured 0 from zeroing the fetch; `cap` bounds engine-specific limits
    (e.g. pgvector's ef_search ceiling, engramdb's corpus size).
    """
    if tenant_id is None:
        fetch = k
    else:
        fetch = max(k, k * max(1, overfetch))
    return min(fetch, cap) if cap is not None else fetch

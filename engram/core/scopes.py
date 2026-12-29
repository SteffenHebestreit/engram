"""Multi-agent scope normalization — core-layer, store-independent.

Lives outside the store modules because both sides of the seam need it: the
search pipeline scope-filters graph siblings before they enter the candidate
pool, and every store backend applies the same membership test in its reads.
Keeping it here means the core layer never imports store code for it.
"""

from __future__ import annotations


def tenant_scopes(tenant_id: str | list[str] | None) -> list[str] | None:
    """Normalize a read-side tenant/scope spec into a scope list (None = unscoped).

    Multi-agent scopes (B3): a chunk is written with ONE `tenant_id` stamp, but a
    read may span a SET of scopes — e.g. an agent's private scope plus its swarm's
    shared scope: `["swarm1:alice", "swarm1:shared"]`. The filter stays a plain
    set-membership test (`tenant_id IN scopes`), the same equality class that
    earned the 0%-leakage guarantee — deliberately NOT a policy engine. Which
    scopes a caller may read is the caller/orchestrator's decision; engram does
    not hold an auth model (same trust contract as single-tenant reads).

    A bare string is one scope. An empty list stays empty and matches nothing: a
    caller that may read no scope must not end up reading all of them.
    """
    if tenant_id is None:
        return None
    if isinstance(tenant_id, str):
        return [tenant_id]
    return list(tenant_id)


def source_scopes(sources: str | list[str] | None) -> list[str] | None:
    """Normalize a read-side source scope-set (None = no source filter).

    Unlike `tenant_id` (a single per-chunk stamp), `sources` filters at the
    DOCUMENT level against the multi-valued, reference-counted `sources` array:
    a document is readable when its sources intersect the requested set. The
    pipeline resolves the set to document ids once per query
    (Store.source_document_ids) and passes them into reads as `doc_ids` — the
    same plain membership test as the tenant filter, document-shaped, so the
    two compose (AND) without touching the write path. A bare string is one
    source; an empty list stays empty and matches nothing (see tenant_scopes).
    """
    if sources is None:
        return None
    if isinstance(sources, str):
        return [sources]
    return list(sources)

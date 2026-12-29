"""Read-side `sources` scope filter (document-level scope-sets).

The 0-leak matrix for the `sources` sibling of tenant scope-sets: documents are
filtered by intersection of their reference-counted `sources` array with the
requested set, resolved once to a document-id set and applied by every
chunk-surfacing read plus the graph-sibling gate. In-process engramdb
conformance here; neo4j/pgvector parity rides the integration suites (the
Cypher/SQL predicates mirror the tenant clauses next to them).
"""

import math

from engram.core.scopes import source_scopes
from engram.stores.store_common import scoped_fetch_k, tenant_fetch_k

# ── helper units ─────────────────────────────────────────────────────────────


def test_source_scopes_normalization():
    assert source_scopes(None) is None
    assert source_scopes("session:s1") == ["session:s1"]  # bare string = one source
    assert source_scopes(["session:s1", "user:u1"]) == ["session:s1", "user:u1"]
    assert source_scopes([]) == []  # may read no source: matches nothing


def test_scoped_fetch_k_and_tenant_back_compat():
    assert scoped_fetch_k(10, False, 8) == 10  # unscoped: exactly k
    assert scoped_fetch_k(10, True, 8) == 80
    assert scoped_fetch_k(10, True, 0) == 10  # clamp: never below k
    assert scoped_fetch_k(10, True, 8, cap=50) == 50
    # the tenant wrapper is unchanged behavior
    assert tenant_fetch_k(10, None, 8) == 10
    assert tenant_fetch_k(10, "t1", 8) == 80


# ── engramdb conformance (in-process, no services) ───────────────────────────

S1, OTHER, WS = "session:s1", "session:other", "workspace:w"


def _store():
    from engram.stores.store_engramdb import EngramDBStore

    return EngramDBStore(None, "f32")


def _vec(seed: float) -> list[float]:
    return [math.cos(seed), math.sin(seed)]


def _rows(doc_id: str, seed: float):
    # untenanted chunks: the sources filter must work on its own, without
    # tenant stamps (the shared-corpus model it exists for)
    return [
        {
            "id": f"{doc_id}:0", "seq": 0, "text": f"note in {doc_id}",
            "summary": "s", "keywords": ["shared-topic"],
            "embeddings": {"content_embedding": _vec(seed)},
            "sparse_weights": None, "near_dup_of": None,
            "tenant_id": None, "context": "",
        }
    ]


async def _sourced_store():
    store = _store()
    await store.save_document("da", "A", [S1], _rows("da", 0.0))
    await store.save_document("db", "B", [OTHER], _rows("db", 0.1))
    await store.save_document("dc", "C", [S1, WS], _rows("dc", 0.2))  # shared doc
    return store


async def test_engramdb_source_document_ids():
    store = await _sourced_store()
    assert sorted(await store.source_document_ids([S1])) == ["da", "dc"]
    assert sorted(await store.source_document_ids([WS])) == ["dc"]
    assert sorted(await store.source_document_ids([S1, OTHER])) == ["da", "db", "dc"]
    assert await store.source_document_ids(["session:nope"]) == []
    assert await store.source_document_ids([]) == []


async def test_engramdb_doc_ids_filter_on_reads():
    from engram.config import get_settings
    from engram.core.channels import resolve_vector_channels

    store = await _sourced_store()
    content = resolve_vector_channels(get_settings())[0]
    allowed = await store.source_document_ids([S1])  # da + dc

    hits = await store.vector_search(content, _vec(0.0), 10, doc_ids=allowed)
    assert {h["doc_id"] for h in hits} == {"da", "dc"}  # never db

    ft = await store.fulltext_search("note", 10, doc_ids=allowed)
    assert {h["doc_id"] for h in ft} == {"da", "dc"}

    # [] = match nothing (the resolver's no-documents case), never "unfiltered"
    assert await store.vector_search(content, _vec(0.0), 10, doc_ids=[]) == []
    assert await store.fulltext_search("note", 10, doc_ids=[]) == []

    # None = no filter (sees everything — proves the gate above is real filtering)
    all_hits = await store.vector_search(content, _vec(0.0), 10)
    assert {h["doc_id"] for h in all_hits} == {"da", "db", "dc"}


async def test_search_sources_end_to_end(monkeypatch):
    from engram.core import rerank as rerank_mod
    from engram.core import search as search_mod

    store = await _sourced_store()

    async def fake_embed_text(client, text):
        return _vec(0.0)

    async def fake_rerank(client, query, texts):
        return [1.0 / (i + 1) for i in range(len(texts))]

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    tune = {"hyde_enabled": False, "autocut_enabled": False, "final_top_k": 20}

    # scoped: only documents whose sources intersect the set — the off-scope
    # db chunk shares the "shared-topic" keyword with the in-scope seeds, so
    # this also exercises the sibling gate (a keyword sibling of an in-scope
    # seed must not smuggle an out-of-scope document into the pool)
    results = await search_mod.search(
        store, None, "note", tuning=tune, sources=[S1]
    )
    assert results, "in-scope documents must still be retrievable"
    assert {r.document_id for r in results} == {"da", "dc"}

    # a single bare-string source behaves like a 1-element set
    ws_only = await search_mod.search(store, None, "note", tuning=tune, sources=WS)
    assert {r.document_id for r in ws_only} == {"dc"}

    # composes with tenant_id (AND): untenanted chunks fail any tenant scope,
    # so tenant + sources together yield nothing here
    both = await search_mod.search(
        store, None, "note", tuning=tune, tenant_id="swarm:alice", sources=[S1]
    )
    assert both == []

    # no matching documents -> fail-closed empty result, not an unscoped read
    none = await search_mod.search(
        store, None, "note", tuning=tune, sources=["session:nope"]
    )
    assert none == []

    # an empty scope list is a caller that may read nothing, on either filter and
    # whatever the other one allows — before the embedding endpoint sees the query
    embedded = []

    async def record_embed(client, text):
        embedded.append(text)
        return _vec(0.0)

    with monkeypatch.context() as m:
        m.setattr(search_mod, "embed_text", record_embed)
        for scope in (
            {"sources": []}, {"tenant_id": []},
            {"sources": [S1], "tenant_id": []}, {"sources": [], "tenant_id": "t"},
        ):
            assert await search_mod.search(store, None, "note", tuning=tune, **scope) == []
    assert not embedded

    # unscoped remains unchanged (sees all three documents)
    unscoped = await search_mod.search(store, None, "note", tuning=tune)
    assert {r.document_id for r in unscoped} == {"da", "db", "dc"}

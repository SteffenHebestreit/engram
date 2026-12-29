"""Store-contract tests: the cross-backend guarantees shared code can't enforce.

The three backends deliberately keep different internals, so their common
behavior is pinned here instead: the store_common helpers themselves, plus an
in-process engramdb conformance pass over the guarantees that drifted before
(ghost-source removal, deleted_chunks=0, the reuse-record round-trip incl.
context, sparse float-coercion). neo4j/pgvector parity for the same behaviors
rides the integration suites, which self-skip without live services.
"""

import pytest

from engram.stores.store_common import (
    coerce_sparse_weights,
    removal_deleted,
    removal_kept,
    reuse_chunk_record,
    sanitize_fulltext_query,
    sanitize_identifier,
    should_delete_document,
    source_removal_outcome,
    tenant_fetch_k,
    tenant_scopes,
)

# ── helper units ─────────────────────────────────────────────────────────────


def test_source_removal_outcome_and_rule():
    # normal removal of the last source -> delete
    remaining, present = source_removal_outcome(["a"], "a")
    assert (remaining, present) == ([], True)
    assert should_delete_document(remaining, present)
    # removal leaving other sources -> keep
    remaining, present = source_removal_outcome(["a", "b"], "a")
    assert (remaining, present) == (["b"], True)
    assert not should_delete_document(remaining, present)
    # GHOST source on an already-unreferenced doc -> must NOT delete
    remaining, present = source_removal_outcome([], "ghost")
    assert (remaining, present) == ([], False)
    assert not should_delete_document(remaining, present)
    # None sources tolerated
    assert source_removal_outcome(None, "x") == ([], False)


def test_removal_result_shapes():
    assert removal_kept(["s"]) == {
        "deleted": False, "remaining_sources": ["s"], "deleted_chunks": 0,
    }
    assert removal_deleted(3)["deleted_chunks"] == 3
    assert removal_deleted(None)["deleted_chunks"] == 0  # never None in results


def test_coerce_sparse_weights_accepts_all_backend_encodings():
    assert coerce_sparse_weights('{"a": 1, "b": 0.5}') == {"a": 1.0, "b": 0.5}  # neo4j JSON
    assert coerce_sparse_weights({"a": 2}) == {"a": 2.0}  # JSONB/int weights -> float
    assert coerce_sparse_weights(None) is None
    assert coerce_sparse_weights("") is None
    assert coerce_sparse_weights("not json") is None  # malformed -> None, never raises
    assert coerce_sparse_weights('["a", "b"]') is None  # non-mapping JSON
    assert coerce_sparse_weights({"a": "NaN-ish", "b": object()}) is None


def test_reuse_chunk_record_shape():
    rec = reuse_chunk_record(
        text="t", summary="s", keywords=["k"], context=None,
        embedding_props=["content_embedding", "summary_embedding"],
        embeddings={"content_embedding": [1.0]},  # summary embedding missing
        sparse_weights={"tok": 1},
    )
    assert rec["context"] == ""  # None normalized, the context-on-reuse contract
    assert rec["embeddings"] == {"content_embedding": [1.0], "summary_embedding": None}
    assert rec["sparse_weights"] == {"tok": 1.0}
    with pytest.raises(TypeError):
        # keyword-only: a backend forgetting a field fails loudly
        reuse_chunk_record("t", "s", ["k"], "", [], {}, None)  # type: ignore[misc]


def test_tenant_fetch_k():
    assert tenant_fetch_k(10, None, 8) == 10  # untenanted: exactly k
    assert tenant_fetch_k(10, "t1", 8) == 80
    assert tenant_fetch_k(10, "t1", 0) == 10  # clamp: never below k
    assert tenant_fetch_k(10, "t1", 8, cap=50) == 50
    assert tenant_fetch_k(10, None, 8, cap=5) == 5


def test_sanitizers():
    assert sanitize_identifier("My-Label!", "label") == "MyLabel"
    with pytest.raises(ValueError, match="label"):
        sanitize_identifier("!!!", "label")
    assert sanitize_fulltext_query('foo AND "bar")') == "foo AND  bar"


def test_tenant_scopes_normalization():
    assert tenant_scopes(None) is None
    assert tenant_scopes("t1") == ["t1"]  # bare string = one scope (back-compat)
    assert tenant_scopes(["a", "shared"]) == ["a", "shared"]
    assert tenant_scopes([]) == []  # may read no scope: matches nothing


# ── engramdb conformance (in-process, no services) ───────────────────────────

PROPS = ["content_embedding"]


def _store():
    from engram.stores.store_engramdb import EngramDBStore

    return EngramDBStore(None, "f32")


def _rows(doc_id: str, n: int = 2):
    return [
        {
            "id": f"{doc_id}:{i}", "seq": i, "text": f"text {i}",
            "summary": f"sum {i}", "keywords": [f"kw{i}"],
            "embeddings": {"content_embedding": [1.0, 0.0]},
            "sparse_weights": {"tok": 1} if i == 0 else None,
            "near_dup_of": None, "tenant_id": None,
            "context": f"ctx {i}",
        }
        for i in range(n)
    ]


async def test_engramdb_ghost_source_removal_keeps_document():
    store = _store()
    await store.save_document("d1", "T", ["s1"], _rows("d1"))
    # remove a source the document never had -> keep, deleted_chunks == 0
    out = await store.remove_document_source("d1", "ghost")
    assert out == {"deleted": False, "remaining_sources": ["s1"], "deleted_chunks": 0}
    assert await store.get_document("d1") is not None
    # remove the real (last) source -> delete with a real chunk count
    out = await store.remove_document_source("d1", "s1")
    assert out["deleted"] is True and out["deleted_chunks"] == 2
    assert await store.get_document("d1") is None


async def test_engramdb_ghost_source_on_unreferenced_doc_not_torn_down():
    store = _store()
    await store.save_document("d1", "T", [], _rows("d1"))  # zero references
    out = await store.remove_document_source("d1", "never-there")
    assert out == {"deleted": False, "remaining_sources": [], "deleted_chunks": 0}
    assert await store.get_document("d1") is not None  # was deleted before the fix


async def test_engramdb_reuse_record_round_trip():
    store = _store()
    await store.save_document("d1", "T", ["s"], _rows("d1"))
    recs = {r["text"]: r for r in await store.fetch_document_chunks("d1", PROPS)}
    r0 = recs["text 0"]
    assert r0["context"] == "ctx 0"  # the context-on-reuse contract
    assert r0["summary"] == "sum 0" and r0["keywords"] == ["kw0"]
    assert r0["embeddings"]["content_embedding"] == [1.0, 0.0]
    assert r0["sparse_weights"] == {"tok": 1.0}  # float-coerced
    assert recs["text 1"]["sparse_weights"] is None


# ── swarm scope-set leakage gate (in-process, no services) ───────────────────
#
# Three scopes in one store: agent Alice's private scope, the swarm's shared
# scope, and agent Bob's private scope. Every document carries the SAME keyword
# (the cross-scope graph-sibling leak path) and near-identical content. A read
# with ["alice", "shared"] must see both of those scopes and NEVER Bob's —
# across every chunk-surfacing read and the full search pipeline.

ALICE, SHARED, BOB = "swarm:alice", "swarm:shared", "swarm:bob"


def _vec(seed: float) -> list[float]:
    import math

    return [math.cos(seed), math.sin(seed)]


def _scope_rows(doc_id: str, scope: str, seed: float):
    return [
        {
            "id": f"{doc_id}:0", "seq": 0, "text": f"note from {scope}",
            "summary": "s", "keywords": ["shared-topic"],
            "embeddings": {"content_embedding": _vec(seed)},
            "sparse_weights": None, "near_dup_of": None,
            "tenant_id": scope, "context": "",
        }
    ]


async def _scoped_store():
    store = _store()
    await store.save_document("da", "A", ["s"], _scope_rows("da", ALICE, 0.0))
    await store.save_document("ds", "S", ["s"], _scope_rows("ds", SHARED, 0.1))
    await store.save_document("db", "B", ["s"], _scope_rows("db", BOB, 0.2))
    return store


async def test_engramdb_scope_set_vector_and_fulltext_reads():
    from engram.config import get_settings
    from engram.core.channels import resolve_vector_channels

    store = await _scoped_store()
    content = resolve_vector_channels(get_settings())[0]
    read_set = [ALICE, SHARED]

    hits = await store.vector_search(content, _vec(0.0), 10, read_set)
    got = {h["tenant_id"] for h in hits}
    assert got == {ALICE, SHARED}  # both readable scopes, never Bob's

    ft = await store.fulltext_search("note", 10, read_set)
    assert {h["tenant_id"] for h in ft} == {ALICE, SHARED}

    near = await store.nearest_chunks(_vec(0.0), 10, -1.0, tenant_id=read_set)
    assert {n["id"] for n in near} == {"da:0", "ds:0"}

    # an empty scope set reads nothing, on every path
    assert await store.vector_search(content, _vec(0.0), 10, []) == []
    assert await store.fulltext_search("note", 10, []) == []
    assert await store.nearest_chunks(_vec(0.0), 10, -1.0, tenant_id=[]) == []

    # back-compat: a bare string is exactly the old single-tenant read
    solo = await store.vector_search(content, _vec(0.0), 10, ALICE)
    assert {h["tenant_id"] for h in solo} == {ALICE}
    # unscoped sees everything (proves the gate above is real filtering)
    all_hits = await store.vector_search(content, _vec(0.0), 10)
    assert {h["tenant_id"] for h in all_hits} == {ALICE, SHARED, BOB}


async def test_engramdb_invalidate_document_default_valid_reads(monkeypatch):
    from engram.core import rerank as rerank_mod
    from engram.core import search as search_mod

    store = await _scoped_store()  # docs: da (alice), ds (shared), db (bob)

    # unknown doc -> False; known doc -> True and reported invalidated
    assert not await store.invalidate_document("nope")
    assert await store.invalidate_document("ds")
    assert await store.invalidated_documents(["da", "ds", "db"]) == {"ds"}
    assert await store.invalidated_documents([]) == set()

    async def fake_embed_text(client, text):
        return _vec(0.0)

    async def fake_rerank(client, query, texts):
        return [1.0 / (i + 1) for i in range(len(texts))]

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    tune = {"hyde_enabled": False, "autocut_enabled": False, "final_top_k": 20}

    # default-valid: the superseded document's chunks stop surfacing...
    results = await search_mod.search(store, None, "note", tuning=tune)
    assert results and "ds:0" not in {r.chunk_id for r in results}
    # ...but nothing was deleted, and audit reads can still see them
    assert await store.get_document("ds") is not None
    audit = await search_mod.search(
        store, None, "note", tuning={**tune, "include_invalidated": True}
    )
    assert "ds:0" in {r.chunk_id for r in audit}
    # re-ingest (delete + save) reinstates: a new version is a new assertion
    await store.delete_document("ds")
    await store.save_document("ds", "S", ["s"], _scope_rows("ds", SHARED, 0.1))
    again = await search_mod.search(store, None, "note", tuning=tune)
    assert "ds:0" in {r.chunk_id for r in again}


async def test_content_addressed_reingest_reinstates_invalidated(monkeypatch):
    # HIGH-severity regression guard: re-ingesting identical (content-addressed)
    # content must reinstate an invalidated document, not stay stuck via the
    # dedup fast path that only registers a new source.
    from engram.core import ingest as ingest_mod
    from engram.core import rerank as rerank_mod
    from engram.core import search as search_mod
    from engram.core.llm import ExtractionResult

    store = _store()

    async def fake_extract(client, chunk):
        return ExtractionResult(keywords=["office"], summary="s")

    async def fake_embed_texts(client, texts):
        return [_vec(0.0) for _ in texts]

    async def fake_embed_text(client, text):
        return _vec(0.0)

    async def fake_rerank(client, query, texts):
        return [1.0 / (i + 1) for i in range(len(texts))]

    monkeypatch.setattr(ingest_mod, "get_extractor", lambda name: fake_extract)
    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    tune = {"hyde_enabled": False, "autocut_enabled": False}

    doc_id, _, _ = await ingest_mod.ingest_document(
        store, None, "the office is in London", source="s1"
    )
    await store.invalidate_document(doc_id)
    r1 = await search_mod.search(store, None, "office", tuning=tune)
    assert doc_id not in {r.document_id for r in r1}  # invalidated -> hidden

    # identical content -> same content-addressed id -> must reinstate
    doc_id2, _, _ = await ingest_mod.ingest_document(
        store, None, "the office is in London", source="s2"
    )
    assert doc_id2 == doc_id
    assert not await store.invalidated_documents([doc_id])  # marker cleared
    r2 = await search_mod.search(store, None, "office", tuning=tune)
    assert doc_id in {r.document_id for r in r2}  # back in results


async def test_engramdb_scope_set_full_pipeline_and_sibling_gate(monkeypatch):
    from engram.core import rerank as rerank_mod
    from engram.core import search as search_mod

    store = await _scoped_store()

    # the shared keyword makes Bob's chunk a graph sibling of Alice's seed —
    # reachable, so only the search-layer scope gate keeps it out of the pool
    sibs = await store.fetch_siblings(["da:0"], 10, 3)
    assert any(s.get("tenant_id") == BOB for s in sibs)  # leak IS reachable

    async def fake_embed_text(client, text):
        return _vec(0.0)

    async def fake_rerank(client, query, texts):
        return [1.0 / (i + 1) for i in range(len(texts))]

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    tune = {"hyde_enabled": False, "autocut_enabled": False, "final_top_k": 20}

    results = await search_mod.search(
        store, None, "note", tenant_id=[ALICE, SHARED], tuning=tune
    )
    assert results
    seen = {r.chunk_id for r in results}
    assert "db:0" not in seen  # 0% leakage: Bob's scope never surfaces
    assert {"da:0", "ds:0"} <= seen  # both readable scopes DO surface

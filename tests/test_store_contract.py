"""Store-contract tests: the cross-backend guarantees shared code can't enforce.

The three backends deliberately keep different internals, so their common
behavior is pinned here instead: the store_common helpers themselves, plus an
in-process engramdb conformance pass over the guarantees that drifted before
(ghost-source removal, deleted_chunks=0, the reuse-record round-trip incl.
context, sparse float-coercion). neo4j/pgvector parity for the same behaviors
rides the integration suites, which self-skip without live services.
"""

import pytest

from app.store_common import (
    coerce_sparse_weights,
    removal_deleted,
    removal_kept,
    reuse_chunk_record,
    sanitize_fulltext_query,
    sanitize_identifier,
    should_delete_document,
    source_removal_outcome,
    tenant_fetch_k,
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


# ── engramdb conformance (in-process, no services) ───────────────────────────

PROPS = ["content_embedding"]


def _store():
    from app.store_engramdb import EngramDBStore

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

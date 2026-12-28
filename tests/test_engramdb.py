"""Engram-DB embedded store — end-to-end via the real pipeline + protocol checks.

Runs fully in-process (no Neo4j/Postgres), so unlike the other backend tests it
never skips. Exercises ingest → vector + fulltext + native-adjacency graph
expansion → the full search pipeline, plus multi-tenant isolation, recency,
feedback, and pickle persistence. Graph proximity is per-hop decay by design.
"""

import hashlib

import numpy as np

from engram.config import get_settings
from engram.core import ingest as ingest_mod
from engram.core import rerank as rerank_mod
from engram.core import search as search_mod
from engram.core.channels import resolve_vector_channels
from engram.core.chunking import get_chunker
from engram.core.llm import ExtractionResult
from engram.stores.store_engramdb import EngramDBStore

SETTINGS = get_settings()
DIM = SETTINGS.embedding_dim

_PARA = " ".join(f"Topic {{n}} sentence {i} with several filler words." for i in range(35))
DOC = "\n\n".join(_PARA.format(n=n) for n in range(3))
KW = [["alpha", "graph"], ["beta"], ["alpha", "vector"]]


def fake_embedding(text: str) -> list[float]:
    seed = int.from_bytes(hashlib.md5(text.encode()).digest()[:4], "big")
    v = np.random.RandomState(seed).normal(size=DIM)
    return (v / np.linalg.norm(v)).tolist()


def _patch_ingest(monkeypatch):
    counter = {"n": 0}

    async def fake_extract(client, chunk):
        idx = min(counter["n"], 2)
        counter["n"] += 1
        return ExtractionResult(keywords=KW[idx], summary=f"Summary of part {idx}.")

    async def fake_embed_texts(client, texts):
        return [fake_embedding(t) for t in texts]

    monkeypatch.setattr(ingest_mod, "get_extractor", lambda name: fake_extract)
    monkeypatch.setattr(ingest_mod, "embed_texts", fake_embed_texts)


async def test_end_to_end(monkeypatch):
    store = EngramDBStore()
    await store.connect()
    await store.init_schema()
    chunks = get_chunker(SETTINGS.chunk_strategy)(DOC, SETTINGS)
    assert len(chunks) == 3
    _patch_ingest(monkeypatch)

    doc_id, count, keywords = await ingest_mod.ingest_document(
        store, None, DOC, title="t", source="s", document_id="d"
    )
    ids = [f"{doc_id}:{i}" for i in range(3)]
    assert count == 3
    assert set(keywords) == {"alpha", "graph", "beta", "vector"}

    content = resolve_vector_channels(SETTINGS)[0]
    # vector search finds the exact chunk back at ~1.0 cosine
    hits = await store.vector_search(content, fake_embedding(chunks[0]), 3)
    assert hits[0]["id"] == ids[0] and hits[0]["score"] > 0.99

    # BM25 fulltext returns the matching chunks
    ft = await store.fulltext_search("topic", 5)
    assert {h["id"] for h in ft} >= set(ids)

    # native-adjacency graph: NEXT_CHUNK seq sibling + shared-keyword sibling
    sibs = await store.fetch_siblings([ids[0]], 5, 3)
    rel = {(s["id"], s["via"]) for s in sibs}
    assert (ids[1], "sequence") in rel       # chunk 1 follows chunk 0
    assert (ids[2], "keyword") in rel        # chunk 2 shares "alpha" with chunk 0

    # full pipeline end to end
    async def fake_embed_text(client, text):
        return fake_embedding(chunks[0])

    async def fake_rerank(client, query, texts):
        return [1.0 / (i + 1) for i in range(len(texts))]

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    results = await search_mod.search(
        store, None, "what is topic zero?", tuning={"hyde_enabled": False}
    )
    assert results and results[0].chunk_id == ids[0]
    assert {ids[1], ids[2]} <= {r.chunk_id for r in results}

    # incremental-reuse read path returns stored vectors
    cached = await store.fetch_document_chunks(doc_id, ["content_embedding"])
    assert len(cached) == 3
    assert all(len(c["embeddings"]["content_embedding"]) == DIM for c in cached)
    await store.close()


async def test_tenant_isolation(monkeypatch):
    store = EngramDBStore()
    await store.connect()
    await store.init_schema()
    _patch_ingest(monkeypatch)
    a, _, _ = await ingest_mod.ingest_document(
        store, None, DOC, source="s", document_id="x", tenant_id="A"
    )
    b, _, _ = await ingest_mod.ingest_document(
        store, None, DOC, source="s", document_id="x", tenant_id="B"
    )
    assert a != b  # ids namespaced per tenant
    content = resolve_vector_channels(SETTINGS)[0]
    q = fake_embedding(get_chunker(SETTINGS.chunk_strategy)(DOC, SETTINGS)[0])
    a_hits = await store.vector_search(content, q, 20, "A")
    assert a_hits and all(h["id"].startswith("A:") for h in a_hits)
    all_hits = await store.vector_search(content, q, 20)
    assert any(h["id"].startswith("B:") for h in all_hits)  # B reachable unfiltered
    ft_a = await store.fulltext_search("topic", 20, "A")
    assert ft_a and not any(h["id"].startswith("B:") for h in ft_a)
    await store.close()


async def test_b1_quantization_preserves_ranking():
    """b1 (binary) quantization + 2-stage rescore (k*16 hamming shortlist → exact-
    cosine rescore) recovers the full-precision top-k on realistic retrieval data —
    relevant docs sit at *well-separated* high cosine (tight clusters), as real
    embeddings do, not the near-orthogonal noise where any 1-bit code is ambiguous.
    n (200) ≫ shortlist (80) so the hamming filter genuinely engages."""
    rng = np.random.RandomState(0)
    n, k, clusters = 200, 5, 10
    vecs = rng.normal(size=(n, DIM)).astype(np.float32)
    # first clusters*k docs form `clusters` tight, well-separated groups of k;
    # the rest are background. A query near a cluster has exactly that cluster as
    # its true top-k — the realistic "relevant set" shape.
    for c in range(clusters):
        center = rng.normal(size=DIM)
        for j in range(k):
            vecs[c * k + j] = center + 0.05 * rng.normal(size=DIM)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = [
        {"id": f"c{i}", "seq": i, "text": f"c{i}", "summary": "", "keywords": [],
         "embeddings": {"content_embedding": vecs[i].tolist()}}
        for i in range(n)
    ]
    store = EngramDBStore(quantization="b1", ann_threshold=0)
    await store.connect()
    await store.init_schema()
    await store.save_document("d", "t", ["s"], chunks)
    content = resolve_vector_channels(SETTINGS)[0]
    for c in range(clusters):
        qv = vecs[c * k] + 0.05 * rng.normal(size=DIM).astype(np.float32)
        qv /= np.linalg.norm(qv)
        truth = {int(i) for i in np.argsort(-(vecs @ qv))[:k]}
        got = {int(h["id"][1:]) for h in await store.vector_search(content, qv.tolist(), k)}
        assert got == truth == set(range(c * k, c * k + k)), (c, sorted(got), sorted(truth))
    await store.close()


async def test_b1_rescore_shortlist_is_load_bearing():
    """Stronger b1 test (vs the tight-cluster smoke above): on harder data — a
    low-rank signal buried in noise, so 1-bit signs are imperfect but exact cosine
    ranks are clear — prove (a) the k*16 over-fetch is LOAD-BEARING (a 1x shortlist
    misses true top-k that 16x recovers) and (b) 16x recovers the bulk of the
    EXACT brute-force top-k. This refutes the 'near-circular cluster test' critique:
    here a narrow shortlist genuinely fails, so the rescore is doing real work."""
    import engram.stores.store_engramdb as m

    rng = np.random.RandomState(1)
    n, k = 400, 10
    sig = rng.normal(size=(n, 8)) @ rng.normal(size=(8, DIM))  # rank-8 signal
    vecs = (sig + 1.5 * rng.normal(size=(n, DIM))).astype(np.float32)  # + heavy noise
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = [
        {"id": f"c{i}", "seq": i, "text": f"c{i}", "summary": "", "keywords": [],
         "embeddings": {"content_embedding": vecs[i].tolist()}}
        for i in range(n)
    ]
    store = EngramDBStore(quantization="b1", ann_threshold=0)
    await store.connect()
    await store.init_schema()
    await store.save_document("d", "t", ["s"], chunks)
    content = resolve_vector_channels(SETTINGS)[0]
    qs = [
        (lambda v: (v / np.linalg.norm(v)).astype(np.float32))(rng.normal(size=DIM))
        for _ in range(15)
    ]
    exacts = [{int(i) for i in np.argsort(-(vecs @ qv))[:k]} for qv in qs]  # oracle

    async def mean_recall_vs_exact(mult):
        m._B1_RESCORE_MULT = mult
        tot = 0.0
        for qv, ex in zip(qs, exacts, strict=False):
            got = {int(h["id"][1:]) for h in await store.vector_search(content, qv.tolist(), k)}
            tot += len(got & ex) / k
        return tot / len(qs)

    shipped = m._B1_RESCORE_MULT
    try:
        r1 = await mean_recall_vs_exact(1)    # narrow: hamming top-k only
        r16 = await mean_recall_vs_exact(16)  # k*16 shortlist + rescore (64 is shipped)
    finally:
        m._B1_RESCORE_MULT = shipped
    assert r16 >= r1 + 0.1, (r1, r16)  # the over-fetch is genuinely load-bearing
    assert r16 >= 0.85, r16            # and recovers the bulk of the exact top-k
    await store.close()


async def test_agent_memory_candidates():
    """Agent-memory write-path: feedback recorded WITH a query embedding lets a
    later *similar* query recall the chunks that were used — and a dissimilar query
    recalls nothing. This is the learning signal a stateless retriever can't make."""
    rng = np.random.RandomState(7)
    n = 30
    vecs = rng.normal(size=(n, DIM)).astype(np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    chunks = [
        {"id": f"c{i}", "seq": i, "text": f"c{i}", "summary": "", "keywords": [],
         "embeddings": {"content_embedding": vecs[i].tolist()}}
        for i in range(n)
    ]
    store = EngramDBStore()
    await store.connect()
    await store.init_schema()
    await store.save_document("d", "t", ["s"], chunks)

    # a past query q1 (some direction) for which the agent *used* chunk c5
    q1 = rng.normal(size=DIM).astype(np.float32)
    q1 /= np.linalg.norm(q1)
    assert await store.record_feedback("q1", ["c5"], "qid1", query_embedding=q1.tolist()) == 1
    # feedback recorded WITHOUT an embedding must not pollute memory recall
    assert await store.record_feedback("q0", ["c9"]) == 1

    # a genuinely-similar later query recalls c5 with high memory_score. Build it
    # as a controlled blend (a small noise vector orthogonal to q1), so cosine is
    # ~0.99 — note: in 1024-d, `q1 + 0.05*normal` is NOT similar (the noise norm
    # ~1.6 dominates), which is exactly why query-query cosine gating matters.
    nz = rng.normal(size=DIM).astype(np.float32)
    nz -= (nz @ q1) * q1
    nz /= np.linalg.norm(nz) or 1.0
    q_sim = 0.9 * q1 + 0.1 * nz
    q_sim /= np.linalg.norm(q_sim)
    hits = await store.memory_candidates(q_sim.tolist(), 0.6, 20)
    assert [h["id"] for h in hits] == ["c5"]
    assert hits[0]["memory_score"] > 0.9
    assert "content_embedding" in hits[0] and hits[0]["text"] == "c5"  # injectable hit

    # an orthogonal query recalls nothing (no similar past query), and c9 (no
    # embedding stored) is never recalled
    q_far = rng.normal(size=DIM).astype(np.float32)
    q_far /= np.linalg.norm(q_far)
    assert await store.memory_candidates(q_far.tolist(), 0.6, 20) == []
    await store.close()


async def test_recency_feedback_and_persistence(monkeypatch, tmp_path):
    path = str(tmp_path / "engramdb.pkl")
    store = EngramDBStore(path)
    await store.connect()
    await store.init_schema()
    _patch_ingest(monkeypatch)
    doc_id, _, _ = await ingest_mod.ingest_document(
        store, None, DOC, source="s", document_id="d"
    )
    ids = [f"{doc_id}:{i}" for i in range(3)]

    ages = await store.get_chunk_recency(ids)
    assert ids[0] in ages and 0.0 <= ages[ids[0]] < 3600.0

    assert await store.record_feedback("q", [ids[0], "missing"], "qid") == 1

    await store.close()  # snapshot to disk

    # reload from the snapshot: data survives
    store2 = EngramDBStore(path)
    await store2.connect()
    doc = await store2.get_document(doc_id)
    assert doc and doc["chunk_count"] == 3
    near = await store2.nearest_chunks(
        fake_embedding(get_chunker(SETTINGS.chunk_strategy)(DOC, SETTINGS)[0]),
        3, 0.9,
    )
    assert any(n["id"] == ids[0] and n["sim"] > 0.99 for n in near)
    await store2.close()

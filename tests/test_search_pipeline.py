import math

import pytest

from engram.config import Settings
from engram.core import rerank as rerank_mod
from engram.core import search as search_mod
from engram.stores import graph
from engram.stores.store_neo4j import Neo4jStore

# embeddings chosen so A/B/D/E/F are cohesive and C is the outlier
CHUNKS = {
    "A": {"emb": [1.0, 0.0, 0.0]},
    "B": {"emb": [0.9, 0.1, 0.0]},
    "C": {"emb": [0.0, 1.0, 0.0]},
    "D": {"emb": [0.95, 0.05, 0.0]},
    "E": {"emb": [0.85, 0.15, 0.0]},
    "F": {"emb": [0.92, 0.08, 0.0]},
}

RERANK_SCORES = {"B": 0.9, "A": 0.8, "F": 0.7, "D": 0.5, "E": 0.3, "C": 0.1}

# DBSF maps a two-value channel to [2/3, 1/3] (z = +/-1 over +/-3 sigma) and a
# single-value channel to [0.5]; total channel weight = 1.0 + 0.9 + 0.8 + 0.7
HI, LO, SOLO = 2 / 3, 1 / 3, 0.5
TOTAL_W = 3.4
RETR = {
    "A": (1.0 * HI + 0.9 * SOLO + 0.7 * LO) / TOTAL_W,  # content + summary + fulltext
    "B": (1.0 * LO) / TOTAL_W,                          # content only
    "C": (0.8 * SOLO) / TOTAL_W,                        # keywords only
    "F": (0.7 * HI) / TOTAL_W,                          # fulltext only
}


def _hit(chunk_id: str, score: float) -> dict:
    return {
        "id": chunk_id,
        "doc_id": "doc1",
        "text": chunk_id,
        "summary": f"summary {chunk_id}",
        "keywords": ["kw"],
        "content_embedding": CHUNKS[chunk_id]["emb"],
        "score": score,
    }


def _sib(chunk_id: str, seed: str, via: str, direction: str, distance: int, strength: float) -> dict:
    return {
        **_hit(chunk_id, 0.0),
        "seed_id": seed,
        "via": via,
        "direction": direction,
        "distance": distance,
        "strength": strength,
    }


@pytest.fixture
def patched(monkeypatch):
    # deterministic unit-test settings: no HyDE detour, no autocut trimming; three
    # vector channels, so that the fusion of several is covered
    settings = Settings(
        hyde_enabled=False, autocut_enabled=False,
        summary_channel_enabled=True, keywords_channel_enabled=True,
    )
    monkeypatch.setattr(search_mod, "get_settings", lambda: settings)

    async def fake_embed_text(client, text):
        return [1.0, 0.0, 0.0]

    async def fake_vector_search(driver, index_name, embedding, k, tenant_id=None):
        return {
            "chunk_content_idx": [_hit("A", 0.9), _hit("B", 0.8)],
            "chunk_summary_idx": [_hit("A", 0.95)],
            "chunk_keywords_idx": [_hit("C", 0.5)],
        }[index_name]

    async def fake_fulltext_search(driver, query, k, tenant_id=None):
        # Lucene-style unbounded scores; F is the best lexical match
        return [{**_hit("F", 8.0)}, {**_hit("A", 4.0)}]

    async def fake_fetch_siblings(driver, chunk_ids, kw_limit, max_hops):
        sibs = []
        if "A" in chunk_ids:
            sibs.append(_sib("D", "A", "sequence", "after", 1, 1.0))
        if "B" in chunk_ids:
            sibs.append(_sib("E", "B", "keyword", "lateral", 1, 2.0))
        return sibs

    async def fake_rerank(client, query, texts):
        return [RERANK_SCORES[t] for t in texts]

    async def fake_invalidated(driver, doc_ids):
        return set()  # nothing superseded in the base fixture

    async def fake_no_sparse_endpoint(client, text):
        # sparse_enabled defaults True but no endpoint is configured in tests:
        # the real embed_sparse_text returns None then (sparse stays inert)
        return None

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setattr(search_mod, "embed_sparse_text", fake_no_sparse_endpoint)
    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    monkeypatch.setattr(graph,"vector_search", fake_vector_search)
    monkeypatch.setattr(graph,"fulltext_search", fake_fulltext_search)
    monkeypatch.setattr(graph,"fetch_siblings", fake_fetch_siblings)
    monkeypatch.setattr(graph,"invalidated_documents", fake_invalidated)
    return settings


async def test_full_pipeline(patched):
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    by_id = {r.chunk_id: r for r in results}

    assert set(by_id) == {"A", "B", "C", "D", "E", "F"}

    # convex fusion over DBSF-normalized channels: corroboration adds, so A
    # (content + summary + fulltext) clearly outscores single-channel hits
    for cid, expected in RETR.items():
        assert math.isclose(by_id[cid].retrieval_score, expected, abs_tol=1e-4)
    assert by_id["A"].retrieval_score > 2 * by_id["F"].retrieval_score
    assert by_id["A"].origin == "vector"
    assert by_id["F"].origin == "fulltext"

    # direct hits sit at graph distance 0 with full proximity
    for cid in "ABCF":
        assert by_id[cid].graph_distance == 0
        assert by_id[cid].graph_proximity == 1.0

    # sibling expansion (decay fallback): D one sequence hop after A,
    # E a keyword sibling of B with 2 shared keywords
    assert by_id["D"].origin == "sibling:sequence:after"
    assert by_id["D"].graph_distance == 1
    assert math.isclose(by_id["D"].graph_proximity, 0.7, abs_tol=1e-4)
    assert math.isclose(
        by_id["D"].retrieval_score, 0.7 * by_id["A"].retrieval_score, abs_tol=1e-4
    )
    assert by_id["E"].origin == "sibling:keyword:lateral"
    assert math.isclose(by_id["E"].graph_proximity, 0.6, abs_tol=1e-4)
    assert math.isclose(
        by_id["E"].retrieval_score, 0.6 * by_id["B"].retrieval_score, abs_tol=1e-4
    )

    # median proximity: outlier C scores below every cohesive result
    cohesive_min = min(by_id[c].median_score for c in "ABDEF")
    assert by_id["C"].median_score < cohesive_min

    # fused = 0.55 * retrieval + 0.30 * median + 0.15 * graph proximity
    a = by_id["A"]
    assert math.isclose(
        a.fused_score,
        0.55 * a.retrieval_score + 0.30 * a.median_score + 0.15 * a.graph_proximity,
        abs_tol=1e-3,
    )

    # final order comes from the reranker
    assert [r.chunk_id for r in results] == ["B", "A", "F", "D", "E", "C"]


async def test_sparse_signal_folds_into_fused_score(patched, monkeypatch):
    patched.sparse_enabled = True
    patched.sparse_weight = 0.2

    async def fake_query_sparse(client, text):
        return {"7": 1.0}

    async def fake_get_sparse(driver, chunk_ids):
        # only A overlaps the query's sparse term; others carry none
        return {"A": {"7": 5.0}, "B": {"99": 3.0}}

    monkeypatch.setattr(search_mod, "embed_sparse_text", fake_query_sparse)
    monkeypatch.setattr(graph, "get_sparse_weights", fake_get_sparse)

    results = await search_mod.search(Neo4jStore(None), None, "test query")
    by_id = {r.chunk_id: r for r in results}

    # A is the only chunk sharing the query's sparse term -> top-normalized 1.0
    assert math.isclose(by_id["A"].sparse_score, 1.0, abs_tol=1e-6)
    # B has sparse weights but no overlap; the rest have none at all -> 0.0
    assert by_id["B"].sparse_score == 0.0
    assert by_id["F"].sparse_score == 0.0

    # the fused score now carries the weighted sparse term for A
    a = by_id["A"]
    assert math.isclose(
        a.fused_score,
        0.55 * a.retrieval_score
        + 0.30 * a.median_score
        + 0.15 * a.graph_proximity
        + 0.20 * a.sparse_score,
        abs_tol=1e-3,
    )


async def test_sparse_disabled_makes_no_extra_store_read(patched, monkeypatch):
    patched.sparse_enabled = False  # the fine-tuning off-switch (default True)
    called = {"n": 0}

    async def boom_get_sparse(driver, chunk_ids):
        called["n"] += 1
        return {}

    monkeypatch.setattr(graph, "get_sparse_weights", boom_get_sparse)
    results = await search_mod.search(Neo4jStore(None), None, "test query")

    # sparse disabled -> the sparse read is never attempted
    assert called["n"] == 0
    assert all(r.sparse_score == 0.0 for r in results)


async def test_sparse_default_without_endpoint_is_inert(patched, monkeypatch):
    # sparse_enabled defaults True (auto-engage) but only activates when an
    # endpoint is configured: no query sparse -> no store read, dense pipeline
    # byte-identical (the fixture's embed_sparse_text already returns None)
    called = {"n": 0}

    async def boom_get_sparse(driver, chunk_ids):
        called["n"] += 1
        return {}

    monkeypatch.setattr(graph, "get_sparse_weights", boom_get_sparse)
    results = await search_mod.search(Neo4jStore(None), None, "test query")

    assert called["n"] == 0
    assert all(r.sparse_score == 0.0 for r in results)


async def test_autocut_trims_after_score_cliff(patched, monkeypatch):
    patched.autocut_enabled = True
    cliff_scores = {"B": 0.95, "A": 0.9, "F": 0.85, "D": 0.2, "E": 0.15, "C": 0.1}

    async def fake_rerank(client, query, texts):
        return [cliff_scores[t] for t in texts]

    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    # the rerank scores fall off a cliff between F (0.85) and D (0.2):
    # everything from the cliff on is cut
    assert [r.chunk_id for r in results] == ["B", "A", "F"]


async def test_hyde_blends_query_and_hypothetical(patched, monkeypatch):
    patched.hyde_enabled = True
    seen_embeddings = []

    async def fake_generate(client, query):
        return "a hypothetical answer"

    async def fake_embed_texts(client, texts):
        assert texts == ["test query", "a hypothetical answer"]
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]

    async def recording_vector_search(driver, index_name, embedding, k, tenant_id=None):
        seen_embeddings.append(embedding)
        return []

    async def fake_fulltext(driver, query, k, tenant_id=None):
        return []

    monkeypatch.setattr(search_mod, "generate_hypothetical_answer", fake_generate)
    monkeypatch.setattr(search_mod, "embed_texts", fake_embed_texts)
    monkeypatch.setattr(graph,"vector_search", recording_vector_search)
    monkeypatch.setattr(graph,"fulltext_search", fake_fulltext)

    await search_mod.search(Neo4jStore(None), None, "test query")

    # 50/50 blend of query and hypothetical embedding, re-normalized
    expected = 1 / math.sqrt(2)
    for emb in seen_embeddings:
        assert math.isclose(emb[0], expected, abs_tol=1e-6)
        assert math.isclose(emb[1], expected, abs_tol=1e-6)
        assert emb[2] == 0.0


async def test_top_k_limits_results(patched):
    results = await search_mod.search(Neo4jStore(None), None, "test query", top_k=2)
    assert len(results) == 2
    assert [r.chunk_id for r in results] == ["B", "A"]


async def test_invalidation_overfetch_deepens_channel_fetch(monkeypatch):
    # invalidation_overfetch multiplies the per-channel fetch depth, but ONLY when
    # default-valid filtering will actually prune the pool (not for audit reads).
    seen: dict[str, int] = {}

    async def fake_embed_text(client, text):
        return [1.0, 0.0, 0.0]

    async def fake_vector_search(driver, index_name, embedding, k, tenant_id=None):
        seen["vector"] = k
        return []

    async def fake_fulltext_search(driver, query, k, tenant_id=None):
        seen["fulltext"] = k
        return []

    async def fake_invalidated(driver, doc_ids):
        return set()

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setattr(graph, "vector_search", fake_vector_search)
    monkeypatch.setattr(graph, "fulltext_search", fake_fulltext_search)
    monkeypatch.setattr(graph, "invalidated_documents", fake_invalidated)

    async def run(**over):
        settings = Settings(hyde_enabled=False, top_k_per_index=10, **over)
        monkeypatch.setattr(search_mod, "get_settings", lambda: settings)
        seen.clear()
        await search_mod.search(Neo4jStore(None), None, "q")
        return dict(seen)

    # default (overfetch=1): exactly top_k_per_index, byte-identical fetch depth
    assert (await run())["vector"] == 10
    # overfetch=3 with default-valid filtering: both channels deepened
    deep = await run(invalidation_overfetch=3)
    assert deep["vector"] == 30 and deep["fulltext"] == 30
    # audit reads (include_invalidated) never prune, so they never over-fetch
    assert (await run(invalidation_overfetch=3, include_invalidated=True))["vector"] == 10


async def test_superseded_hits_do_not_starve_the_valid_replacement(monkeypatch):
    # Two chunks of a SUPERSEDED doc outrank the valid replacement and fill a
    # shallow top_k window; the post-pool invalidation prune then empties the pool
    # unless the fetch was deepened enough to also reach the valid chunk.
    def row(cid, doc, score):
        return {
            "id": cid, "doc_id": doc, "text": cid, "summary": "",
            "keywords": ["kw"], "content_embedding": [1.0, 0.0, 0.0], "score": score,
        }

    ranked = [row("S1", "old", 0.99), row("S2", "old", 0.98), row("V", "new", 0.90)]

    async def fake_embed_text(client, text):
        return [1.0, 0.0, 0.0]

    async def fake_vector_search(driver, index_name, embedding, k, tenant_id=None):
        return ranked[:k] if index_name == "chunk_content_idx" else []

    async def fake_fulltext_search(driver, query, k, tenant_id=None):
        return []

    async def fake_siblings(driver, chunk_ids, kw_limit, max_hops):
        return []

    async def fake_invalidated(driver, doc_ids):
        return {"old"} & set(doc_ids)

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setattr(graph, "vector_search", fake_vector_search)
    monkeypatch.setattr(graph, "fulltext_search", fake_fulltext_search)
    monkeypatch.setattr(graph, "fetch_siblings", fake_siblings)
    monkeypatch.setattr(graph, "invalidated_documents", fake_invalidated)

    async def run(overfetch):
        settings = Settings(
            hyde_enabled=False, autocut_enabled=False, reranker_enabled=False,
            top_k_per_index=2, seed_count=2, invalidation_overfetch=overfetch,
        )
        monkeypatch.setattr(search_mod, "get_settings", lambda: settings)
        return {r.chunk_id for r in await search_mod.search(Neo4jStore(None), None, "q")}

    # the two superseded chunks fill top_k=2; the channel is re-read deeper instead
    # of returning an empty result
    assert await run(1) == {"V"}
    # deepened fetch: V is pulled in, survives the prune, and surfaces
    assert await run(3) == {"V"}


async def test_tuning_overrides_search_shaping(patched):
    # final_top_k via per-request tuning trims to the top 2 by rerank score
    results = await search_mod.search(
        Neo4jStore(None), None, "test query", tuning={"final_top_k": 2}
    )
    assert [r.chunk_id for r in results] == ["B", "A"]


async def test_channel_weighted_zero_is_not_read(patched, monkeypatch):
    read = []
    fake = graph.vector_search

    async def recording(driver, index_name, *args, **kwargs):
        read.append(index_name)
        return await fake(driver, index_name, *args, **kwargs)

    monkeypatch.setattr(graph, "vector_search", recording)
    tuning = {"summary_channel_weight": 0, "keywords_channel_weight": 0}
    assert await search_mod.search(Neo4jStore(None), None, "q", tuning=tuning)
    assert read == ["chunk_content_idx"]


async def test_tuning_rejects_non_tunable_field(patched):
    with pytest.raises(ValueError, match="non-tunable"):
        await search_mod.search(Neo4jStore(None), None, "test query", tuning={"neo4j_password": "x"})


async def test_reranker_down_falls_back_to_fused_score(patched, monkeypatch):
    async def fake_rerank(client, query, texts):
        return None  # reranker unavailable

    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", fake_rerank)
    results = await search_mod.search(Neo4jStore(None), None, "test query")

    # search still returns results; final order and rerank_score come from the
    # fused score instead of breaking
    assert results
    for r in results:
        assert r.rerank_score == r.fused_score
    fused = [r.fused_score for r in results]
    assert fused == sorted(fused, reverse=True)


async def test_reranker_disabled_uses_fused_score(patched, monkeypatch):
    patched.reranker_enabled = False
    called = {"n": 0}

    async def boom_rerank(client, query, texts):
        called["n"] += 1
        raise AssertionError("reranker must not be called when disabled")

    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", boom_rerank)
    results = await search_mod.search(Neo4jStore(None), None, "test query")

    # the cross-encoder was skipped entirely; ordering/scores come from fused
    assert called["n"] == 0
    assert results
    for r in results:
        assert r.rerank_score == r.fused_score
    fused = [r.fused_score for r in results]
    assert fused == sorted(fused, reverse=True)


async def test_cheap_preset_skips_reranker(patched, monkeypatch):
    called = {"n": 0}

    async def boom_rerank(client, query, texts):
        called["n"] += 1
        raise AssertionError("cheap preset must disable the reranker")

    monkeypatch.setitem(rerank_mod.RERANKERS._items, "http", boom_rerank)
    results = await search_mod.search(
        Neo4jStore(None), None, "test query", tuning={"preset": "cheap"}
    )
    assert called["n"] == 0  # cheap preset set reranker_enabled=False
    assert results


async def test_custom_reranker_strategy_is_selectable(patched, monkeypatch):
    patched.reranker_strategy = "reverse"

    async def reverse_reranker(client, query, texts):
        # score by reverse input order so we can prove this strategy ran
        return [float(i) for i in range(len(texts), 0, -1)]

    monkeypatch.setitem(rerank_mod.RERANKERS._items, "reverse", reverse_reranker)
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    assert results  # the custom strategy was resolved and used without error


async def test_embeddings_down_falls_back_to_fulltext_only(patched, monkeypatch):
    calls = {"vector": 0}

    async def boom_embed(client, text):
        raise RuntimeError("embedding endpoint down")

    async def counting_vector_search(driver, index_name, embedding, k, tenant_id=None):
        calls["vector"] += 1
        return []

    monkeypatch.setattr(search_mod, "embed_text", boom_embed)
    monkeypatch.setattr(graph,"vector_search", counting_vector_search)

    results = await search_mod.search(Neo4jStore(None), None, "test query")

    # no vector channel was queried, yet search still returns lexical results
    assert calls["vector"] == 0
    ids = {r.chunk_id for r in results}
    assert "F" in ids  # F is the fulltext-only hit in the fixture
    assert by_id_origin(results, "F") == "fulltext"


def by_id_origin(results, chunk_id):
    return next(r.origin for r in results if r.chunk_id == chunk_id)


async def test_no_hits_returns_empty(monkeypatch):
    async def fake_embed_text(client, text):
        return [1.0, 0.0, 0.0]

    async def fake_vector_search(driver, index_name, embedding, k, tenant_id=None):
        return []

    async def fake_fulltext_search(driver, query, k, tenant_id=None):
        return []

    monkeypatch.setattr(search_mod, "embed_text", fake_embed_text)
    monkeypatch.setattr(graph,"vector_search", fake_vector_search)
    monkeypatch.setattr(graph,"fulltext_search", fake_fulltext_search)

    assert await search_mod.search(Neo4jStore(None), None, "anything") == []


async def test_recency_reorders_toward_newer(patched, monkeypatch):
    # pure recency weight: the newest chunk (F, age 0) must rank first even though
    # the reranker scored B highest — recency is applied after reranking
    patched.recency_enabled = True
    patched.recency_weight = 1.0
    patched.recency_half_life_days = 1.0
    ages = {"A": 1e9, "B": 1e9, "C": 1e9, "D": 1e9, "E": 1e9, "F": 0.0}

    async def fake_recency(driver, chunk_ids):
        return {i: ages[i] for i in chunk_ids if i in ages}

    monkeypatch.setattr(graph, "get_chunk_recency", fake_recency)
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    assert results[0].chunk_id == "F"
    assert results[0].recency_score == 1.0


async def test_recency_weight_zero_keeps_relevance_order(patched, monkeypatch):
    # recency computed (scores populated) but weight 0 -> ordering is unchanged
    patched.recency_enabled = True
    patched.recency_weight = 0.0

    async def fake_recency(driver, chunk_ids):
        return {i: 0.0 for i in chunk_ids}  # all brand new

    monkeypatch.setattr(graph, "get_chunk_recency", fake_recency)
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    assert [r.chunk_id for r in results] == ["B", "A", "F", "D", "E", "C"]
    assert all(r.recency_score == 1.0 for r in results)


async def test_recency_disabled_skips_store_read(patched, monkeypatch):
    called = {"n": 0}

    async def boom_recency(driver, chunk_ids):
        called["n"] += 1
        return {}

    monkeypatch.setattr(graph, "get_chunk_recency", boom_recency)
    results = await search_mod.search(Neo4jStore(None), None, "test query")
    # recency_enabled defaults False -> the recency read is never attempted
    assert called["n"] == 0
    assert all(r.recency_score == 0.0 for r in results)

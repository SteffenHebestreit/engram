"""engramdb retrieval against brute-force oracles, across writes, scopes and the
exact / ANN / b1 paths."""

import asyncio
import math
import re
from collections import Counter

import numpy as np
import pytest

from engram.config import Settings
from engram.core.channels import resolve_vector_channels
from engram.stores.engramdb_index import HAS_USEARCH, tokenize, top_scored
from engram.stores.store_engramdb import EngramDBStore

CONTENT = resolve_vector_channels(Settings())[0]
DIM = 48


def _vectors(n: int, seed: int = 0, dim: int = DIM) -> np.ndarray:
    rng = np.random.RandomState(seed)
    v = rng.normal(size=(n, 12)) @ rng.normal(size=(12, dim)) + 0.5 * rng.normal(size=(n, dim))
    return v.astype(np.float32)


def _doc(i: int, vec, text: str = "x", keywords=(), tenant=None) -> list[dict]:
    return [{"id": f"d{i}:0", "seq": 0, "text": text, "summary": "",
             "keywords": list(keywords), "tenant_id": tenant,
             "embeddings": {"content_embedding": vec}}]


def _oracle(vectors: dict[int, np.ndarray], q: np.ndarray, k: int) -> list[str]:
    ids = sorted(vectors)
    mat = np.stack([vectors[i] for i in ids])
    sims = mat @ q / (np.linalg.norm(mat, axis=1) * np.linalg.norm(q))
    return [f"d{ids[j]}:0" for j in np.argsort(-sims)[:k]]


async def _ids(store, q, k=10, **scope) -> list[str]:
    return [h["id"] for h in await store.vector_search(CONTENT, q.tolist(), k, **scope)]


async def _settle(store) -> None:
    """Let a scheduled ANN build finish."""
    if store._ann_builds:
        await asyncio.gather(*store._ann_builds)


async def test_exact_search_tracks_every_write():
    rng = np.random.RandomState(3)
    vecs = _vectors(400)
    store, live = EngramDBStore(), {}
    for step in range(600):
        i = int(rng.randint(400))
        if i in live and rng.rand() < 0.4:
            await store.delete_document(f"d{i}")
            del live[i]
        else:
            live[i] = vecs[i] + rng.normal(size=DIM).astype(np.float32) * 0.1
            await store.save_document(f"d{i}", "", ["s"], _doc(i, live[i]))
        if step % 25 == 0 and live:
            q = _vectors(1, seed=step)[0]
            assert await _ids(store, q) == _oracle(live, q, 10)
    assert len(store._slot_chunk) <= 400  # freed slots are reused


@pytest.mark.skipif(not HAS_USEARCH, reason="needs usearch")
async def test_ann_serves_exactly_while_building_and_stays_correct_after_writes():
    n = 1500
    vecs = _vectors(n)
    store = EngramDBStore(quantization="f16", ann_threshold=200)
    live = {i: vecs[i] for i in range(n)}
    for i in range(n):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vecs[i]))
    column = store._columns["content_embedding"]
    queries = _vectors(20, seed=9)

    assert await _ids(store, queries[0]) == _oracle(live, queries[0], 10)  # exact so far
    assert not column.ann_ready() and store._ann_builds
    # writes landing during the build must not be lost to, or resurrected by, it
    live[0] = queries[1].copy()
    await store.save_document("d0", "", ["s"], _doc(0, live[0]))
    await store.delete_document("d1")
    del live[1]
    await _settle(store)
    assert column.ann_ready()

    # and after it: deletes, replacements in reused slots, additions
    best = _oracle(live, queries[2], 1)[0]
    await store.delete_document(best.split(":")[0])
    del live[int(best[1:-2])]
    live[n] = queries[3].copy()
    await store.save_document(f"d{n}", "", ["s"], _doc(n, live[n]))
    assert (await _ids(store, queries[1]))[0] == "d0:0"
    assert best not in await _ids(store, queries[2])
    assert (await _ids(store, queries[3]))[0] == f"d{n}:0"
    recall = np.mean([
        len(set(await _ids(store, q)) & set(_oracle(live, q, 10))) / 10 for q in queries
    ])
    # the graph is approximate and its parallel build differs from run to run; the
    # point here is that merging and filtering lose nothing big
    assert recall > 0.95
    assert len(store._ann_builds) == 0  # a handful of writes is no reason to rebuild


@pytest.mark.skipif(not HAS_USEARCH, reason="needs usearch")
async def test_every_chunk_can_be_found_once_the_graph_serves():
    """usearch's parallel insert leaves some vectors unreachable in the graph (~1 %);
    a chunk among them would never be found by its own embedding."""
    n = 4097  # one more than a build step, so that the last one has a single row
    vecs = _vectors(n)
    store = EngramDBStore(quantization="f16", ann_threshold=100)
    for i in range(n):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vecs[i]))
    await _ids(store, vecs[0])
    await _settle(store)
    column = store._columns["content_embedding"]
    assert column.ann_ready()
    lost = [i for i in range(n) if await _ids(store, vecs[i], 1) != [f"d{i}:0"]]
    assert lost == []
    assert not column.ann_wants_build(100)  # the tail they form is no reason to rebuild


@pytest.mark.skipif(not HAS_USEARCH, reason="needs usearch")
async def test_dead_graph_entries_do_not_crowd_out_live_ones():
    n = 1000
    vecs = _vectors(n)
    spot = _vectors(1, seed=3)[0]
    vecs[:200] = spot + 0.01 * vecs[:200]  # versions of one fact, all near the query
    store = EngramDBStore(quantization="f16", ann_threshold=100)
    for i in range(n):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vecs[i]))
    await _ids(store, spot)
    await _settle(store)
    assert store._columns["content_embedding"].ann_ready()
    for i in range(195):
        await store.delete_document(f"d{i}")
    got = await _ids(store, spot, 10)
    assert len(got) == 10
    # the graph is approximate, and 200 all but equal vectors are its worst case: it
    # misses one of the five in ~3 % of the builds
    assert len(set(got) & {f"d{i}:0" for i in range(195, 200)}) >= 4


@pytest.mark.skipif(not HAS_USEARCH, reason="needs usearch")
async def test_a_failing_ann_build_leaves_search_exact(monkeypatch):
    vecs = _vectors(300)
    store = EngramDBStore(quantization="f16", ann_threshold=100)
    for i in range(300):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vecs[i]))
    column = store._columns["content_embedding"]
    builds = []

    def out_of_memory(slots):
        builds.append(1)
        raise MemoryError

    monkeypatch.setattr(column, "_build", out_of_memory)
    want = _oracle(dict(enumerate(vecs)), vecs[7], 10)
    for _ in range(3):
        assert await _ids(store, vecs[7]) == want
        await _settle(store)
    assert len(builds) == 1  # not once per search


@pytest.mark.skipif(not HAS_USEARCH, reason="needs usearch")
async def test_close_does_not_wait_for_a_whole_ann_build():
    n = 9000  # more than the two build steps that may already be under way
    vecs = _vectors(n)
    store = EngramDBStore(quantization="f16", ann_threshold=100)
    for i in range(n):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vecs[i]))
    await _ids(store, vecs[0])
    assert store._ann_builds
    await store.close()
    assert not store._columns["content_embedding"].ann_ready()


@pytest.mark.parametrize("quantization", ["f32", "f16", "b1"])
@pytest.mark.parametrize("share", [0.004, 0.02, 0.1, 0.5])
async def test_scoped_search_finds_the_scope(quantization, share):
    """A small scope in a large corpus must come back full: filtering a global
    top-N instead returned 0.1 of 12 hits at 0.1 % (measured before the fix)."""
    n, k = 2000, 8
    # one bit per dimension only ranks usefully at embedding-sized dimensions
    dim = 1024 if quantization == "b1" else DIM
    vecs = _vectors(n, dim=dim)
    store = EngramDBStore(quantization=quantization, ann_threshold=100)
    for i in range(n):
        await store.save_document(
            f"d{i}", "", ["s"], _doc(i, vecs[i], tenant="t" if i < n * share else "other"))
    q = vecs[int(n * share) // 2] + 0.3 * _vectors(1, seed=1, dim=dim)[0]
    await _ids(store, q)
    await _settle(store)
    inside = {i: vecs[i] for i in range(int(n * share))}
    want = _oracle(inside, q, k)
    doc_ids = [f"d{i}" for i in inside]
    for scope in ({"doc_ids": doc_ids}, {"tenant_id": "t"},
                  {"tenant_id": ["t", "other"], "doc_ids": doc_ids}):
        got = await _ids(store, q, k, **scope)
        assert len(got) == len(want)
        assert len(set(got) & set(want)) >= len(want) - 1
        if len(inside) <= 100:
            assert got == want  # below the threshold: exact, in order
    assert await _ids(store, q, k, tenant_id="nobody") == []
    assert await _ids(store, q, k, doc_ids=[]) == []


async def test_bm25_matches_the_formula_across_writes():
    rng = np.random.RandomState(0)
    store, live = EngramDBStore(), {}
    vec = np.ones(4, dtype=np.float32)
    for _ in range(150):
        i = int(rng.randint(40))
        if i in live and rng.rand() < 0.3:
            await store.delete_document(f"d{i}")
            del live[i]
        else:
            live[i] = " ".join(f"w{w}" for w in rng.zipf(1.5, size=rng.randint(3, 30)) % 25)
            await store.save_document(f"d{i}", "", ["s"], _doc(i, vec, live[i]))

    def oracle(query: str) -> dict[str, float]:
        docs = {f"d{i}:0": Counter(re.findall(r"\w+", t)) for i, t in live.items()}
        avg = sum(sum(c.values()) for c in docs.values()) / len(docs)
        out: dict[str, float] = {}
        for term in set(query.split()):
            df = sum(term in c for c in docs.values())
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            for cid, c in docs.items():
                if c[term]:
                    dl = sum(c.values())
                    out[cid] = out.get(cid, 0.0) + idf * c[term] * 2.5 / (
                        c[term] + 1.5 * (0.25 + 0.75 * dl / avg))
        return out

    for query in ("w1 w2 w3", "w1", "w7 w7 w20", "absent"):
        want = oracle(query)
        got = await store.fulltext_search(query, 100)
        assert {h["id"] for h in got} == set(want)
        for h in got:
            assert math.isclose(h["score"], want[h["id"]], rel_tol=1e-9)
        assert [h["score"] for h in got] == sorted((h["score"] for h in got), reverse=True)
        scoped = await store.fulltext_search(query, 100, doc_ids=["d1", "d2", "d3"])
        assert {h["id"] for h in scoped} == set(want) & {"d1:0", "d2:0", "d3:0"}


def test_tokenize_matches_unicode_spelling_variants():
    import unicodedata

    assert tokenize(unicodedata.normalize("NFD", "Prüfgröße")) == tokenize("PRÜFGRÖSSE")
    assert tokenize("Hello, World_1 2.5") == ["hello", "world_1", "2", "5"]
    assert tokenize("") == tokenize(None) == []


def test_top_scored_breaks_ties_by_slot():
    slots, scores = np.array([5, 3, 9, 1]), np.array([1.0, 2.0, 2.0, 1.0])
    assert [s for s, _ in top_scored(slots, scores, 3)] == [3, 9, 1]
    assert top_scored(slots, np.full(4, -np.inf), 3) == []


async def test_keyword_siblings_are_ranked_and_reproducible():
    store, vec = EngramDBStore(), np.ones(4, dtype=np.float32)
    keywords = [["a", "b", "c"], ["a"], ["a", "b"], ["B", "a", "C"], ["z"], ["a"], ["c"]]
    for i, kws in enumerate(keywords):
        await store.save_document(f"d{i}", "", ["s"], _doc(i, vec, keywords=kws))
    sibs = await store.fetch_siblings(["d0:0"], 4, 1)
    # most shared keywords first, ties in insertion order, never the seed
    assert [(s["id"], s["strength"]) for s in sibs] == [
        ("d3:0", 3.0), ("d2:0", 2.0), ("d1:0", 1.0), ("d5:0", 1.0)]


async def test_nearest_chunks_looks_past_the_excluded_document():
    store = EngramDBStore()
    base = np.array([1.0, 0, 0, 0], dtype=np.float32)
    own = [{**_doc(0, base)[0], "id": f"d0:{i}", "seq": i} for i in range(6)]
    await store.save_document("d0", "", ["s"], own)
    await store.save_document("d1", "", ["s"], _doc(1, base + [0, 0.1, 0, 0]))
    await store.save_document("d2", "", ["s"], _doc(2, base + [0, 5, 0, 0]))
    near = await store.nearest_chunks(base.tolist(), 2, 0.9, exclude_doc_id="d0")
    assert [n["id"] for n in near] == ["d1:0"]

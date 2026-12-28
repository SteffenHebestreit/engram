"""Supersession by key, point-in-time reads and small-scope recall — the same
contract on every backend (Neo4j / pgvector skip without a live server)."""

import asyncio
import hashlib
import time
import uuid
from datetime import UTC, datetime

import numpy as np
import pytest

from engram.config import get_settings
from engram.core import ingest as ingest_mod
from engram.core import search as search_mod
from engram.core.channels import resolve_vector_channels
from engram.core.ingest import ingest_document
from engram.core.llm import ExtractionResult
from engram.stores.store import Store
from engram.stores.store_engramdb import EngramDBStore

DIM = get_settings().embedding_dim
OFFLINE = {"reranker_enabled": False, "autocut_enabled": False}


def _embed(text: str) -> list[float]:
    """Near-identical vectors for texts that share their first word."""
    def direction(s: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.md5(s.encode()).digest()[:4], "big")
        v = np.random.RandomState(seed).normal(size=DIM)
        return v / np.linalg.norm(v)

    v = direction(text.split()[0]) + 0.1 * direction(text)
    return (v / np.linalg.norm(v)).tolist()


@pytest.fixture(params=["engramdb", "neo4j", "pgvector"])
async def store(request, monkeypatch):
    async def embed_texts(client, texts):
        return [_embed(t or "-") for t in texts]

    async def embed_text(client, text):
        return _embed(text)

    async def extract(client, chunk):
        return ExtractionResult(keywords=[], summary="")

    monkeypatch.setattr(ingest_mod, "embed_texts", embed_texts)
    monkeypatch.setattr(ingest_mod, "get_extractor", lambda name: extract)
    monkeypatch.setattr(search_mod, "embed_text", embed_text)

    if request.param == "engramdb":
        s = EngramDBStore()
    elif request.param == "neo4j":
        pytest.importorskip("neo4j")
        from engram.stores.store_neo4j import Neo4jStore as cls

        s = cls()
    else:
        pytest.importorskip("psycopg_pool")
        from engram.stores.store_pgvector import PgvectorStore

        s = PgvectorStore(get_settings().postgres_dsn)
    try:
        await s.connect()
        await s.verify_connectivity()
    except Exception as exc:
        pytest.skip(f"{request.param} not reachable: {type(exc).__name__}")
    await s.init_schema()
    if request.param == "neo4j":
        async with s._driver.session() as session:
            await (await session.run("CALL db.awaitIndexes(60)")).consume()
    s.created = []
    yield s
    for doc_id in s.created:
        await s.delete_document(doc_id)
    await s.close()


async def _ingest(store, text, **kwargs) -> str:
    doc_id, _, _ = await ingest_document(store, None, text, source="t", **kwargs)
    if doc_id not in store.created:
        store.created.append(doc_id)
    return doc_id


async def _found(store, query, **kwargs) -> list[str]:
    results = await search_mod.search(store, None, query, tuning=OFFLINE, **kwargs)
    return [r.document_id for r in results]


async def test_newest_document_with_a_key_replaces_the_others(store):
    tenant, w = uuid.uuid4().hex, f"employer{uuid.uuid4().hex}"
    first = await _ingest(store, f"{w} is Acme", tenant_id=tenant, supersede_key="alice/job")
    other = await _ingest(store, f"{w} of Bob is Acme", tenant_id=tenant, supersede_key="bob/job")
    time.sleep(0.05)  # Windows clocks tick every ~16 ms
    before = datetime.now(UTC)
    time.sleep(0.05)
    second = await _ingest(store, f"{w} is Globex", tenant_id=tenant, supersede_key="alice/job")

    assert set(await _found(store, w, tenant_id=tenant)) == {second, other}
    # the history stays readable
    assert set(await _found(store, w, tenant_id=tenant, as_of=before)) == {first, other}
    assert await _found(store, w, tenant_id=tenant, as_of=datetime(2001, 1, 1)) == []
    info = {d["id"]: d for d in await store.list_documents()}
    assert info[first]["superseded_by"] == second and info[first]["invalidated_at"]
    assert info[second]["superseded_by"] is None and info[second]["invalidated_at"] is None
    # a listed timestamp names the instant it says: created <= t < invalidated
    created = datetime.fromisoformat(info[second]["created_at"])
    assert set(await _found(store, w, tenant_id=tenant, as_of=created)) == {second, other}

    # re-ingesting the current statement only reinforces it
    assert await _ingest(
        store, f"{w} is Globex", tenant_id=tenant, supersede_key="alice/job") == second
    assert set(await _found(store, w, tenant_id=tenant)) == {second, other}


async def test_returning_to_an_earlier_value_keeps_the_history(store):
    tenant, w = uuid.uuid4().hex, f"door{uuid.uuid4().hex}"
    say = {"tenant_id": tenant, "supersede_key": "door"}
    opened = await _ingest(store, f"{w} open", **say)
    time.sleep(0.05)
    then = datetime.now(UTC)
    time.sleep(0.05)
    closed = await _ingest(store, f"{w} closed", **say)
    time.sleep(0.05)
    later = datetime.now(UTC)
    time.sleep(0.05)
    again = await _ingest(store, f"{w} open", **say)

    assert await _found(store, w, tenant_id=tenant) == [again]
    assert await _found(store, w, tenant_id=tenant, as_of=then) == [opened]
    assert await _found(store, w, tenant_id=tenant, as_of=later) == [closed]
    assert await _ingest(store, f"{w} open", **say) == again  # the current one again


async def test_the_same_text_under_two_keys_is_two_statements(store):
    tenant, w = uuid.uuid4().hex, f"Berlin{uuid.uuid4().hex}"
    alice = await _ingest(store, w, tenant_id=tenant, supersede_key="alice/city")
    bob = await _ingest(store, w, tenant_id=tenant, supersede_key="bob/city")
    assert alice != bob
    await _ingest(store, f"{w} no more", tenant_id=tenant, supersede_key="bob/city")
    assert await store.invalidated_documents([alice, bob]) == {bob}


async def test_a_new_version_without_the_key_keeps_it(store):
    tenant, w = uuid.uuid4().hex, f"plan{uuid.uuid4().hex}"
    doc = await _ingest(store, f"{w} A", tenant_id=tenant, document_id="p1", supersede_key="plan")
    assert await _ingest(store, f"{w} A, corrected", tenant_id=tenant, document_id="p1") == doc
    new = await _ingest(store, f"{w} B", tenant_id=tenant, supersede_key="plan")
    assert await _found(store, w, tenant_id=tenant) == [new]


async def test_invalidating_a_superseded_document_keeps_its_end(store):
    tenant, w = uuid.uuid4().hex, f"boss{uuid.uuid4().hex}"
    old = await _ingest(store, f"{w} Ada", tenant_id=tenant, supersede_key="boss")
    time.sleep(0.05)
    new = await _ingest(store, f"{w} Eve", tenant_id=tenant, supersede_key="boss")
    time.sleep(0.05)
    between = datetime.now(UTC)
    time.sleep(0.05)
    assert await store.invalidate_document(old)
    assert await _found(store, w, tenant_id=tenant, as_of=between) == [new]


async def test_concurrent_statements_leave_one_current(store):
    tenant = uuid.uuid4().hex
    for round_ in range(5):
        docs = await asyncio.gather(*(
            _ingest(store, f"r{round_} says {i}", tenant_id=tenant, supersede_key="race")
            for i in range(4)
        ))
        assert len(set(docs) - await store.invalidated_documents(docs)) == 1


async def test_an_ingest_that_broke_off_can_be_repeated(store):
    """Neo4j writes the document before its chunks: it can exist without any."""
    tenant, name = uuid.uuid4().hex, uuid.uuid4().hex
    await store.save_document(f"{tenant}:{name}", "", ["t"], [])
    doc = await _ingest(store, f"text {name}", tenant_id=tenant, document_id=name)
    assert (await store.get_document(doc))["chunk_count"] == 1


async def test_a_store_without_support_refuses_before_writing():
    """A plugin that subclasses the protocol inherits its "not supported" methods."""
    class Plugin(Store):
        async def save_document(self, *args):
            raise AssertionError("written although it cannot honor the key")

        async def get_document(self, doc_id):
            return None

    with pytest.raises(NotImplementedError):
        await ingest_document(Plugin(), None, "x", source="t", supersede_key="k")


async def test_keys_are_separate_per_tenant(store):
    w, run = f"city{uuid.uuid4().hex}", uuid.uuid4().hex
    a = await _ingest(store, f"{w} Berlin", tenant_id=f"{run}a", supersede_key="k")
    b = await _ingest(store, f"{w} Hamburg", tenant_id=f"{run}b", supersede_key="k")
    assert await store.invalidated_documents([a, b]) == set()


async def test_a_long_history_does_not_hide_the_current_version(store):
    """Every old version sits next to the current one and fills the channels."""
    tenant, w = uuid.uuid4().hex, f"counter{uuid.uuid4().hex}"
    for i in range(30):
        last = await _ingest(
            store, f"{w} value {i}", tenant_id=tenant, supersede_key="counter")
    query = f"{w} value 0"  # closest to the oldest version
    assert await _found(store, query, tenant_id=tenant) == [last]


async def test_a_history_longer_than_any_deeper_read_does_not_hide_it_either(store):
    """Unscoped, and with more old versions than 16x the channel depth (and than
    the 40 rows pgvector's index returns by default)."""
    w = f"sensor{uuid.uuid4().hex}"
    for i in range(70):
        last = await _ingest(store, f"{w} value {i}", supersede_key=w)
    results = await search_mod.search(
        store, None, f"{w} value 0", tuning={**OFFLINE, "top_k_per_index": 3})
    hit = next(r for r in results if r.document_id == last)
    assert "content" in hit.channels  # not only by its words
    assert not [r for r in results if r.document_id in store.created[:-1]]


async def test_document_id_collision_between_tenants_is_refused(store):
    """"a" + "b:x" and "a:b" + "x" are the same namespaced id."""
    a, w = uuid.uuid4().hex, f"secret{uuid.uuid4().hex}"
    doc = await _ingest(store, f"{w} one", tenant_id=a, document_id="b:x")
    with pytest.raises(ValueError, match="another tenant"):
        await _ingest(store, f"{w} two", tenant_id=f"{a}:b", document_id="x")
    assert await _found(store, w, tenant_id=a) == [doc]


async def test_small_scope_in_a_large_corpus_is_found_completely(store):
    """600 closer documents outside the scope must not push its 12 out."""
    channel = resolve_vector_channels(get_settings())[0]
    props = [c.embedding_prop for c in resolve_vector_channels(get_settings())]
    rng = np.random.RandomState(0)
    q = rng.normal(size=DIM)
    q /= np.linalg.norm(q)
    run = uuid.uuid4().hex

    def rows(doc_id: str, n: int, noise: float) -> list[dict]:
        out = []
        for i in range(n):
            v = rng.normal(size=DIM)
            v = q + noise * v / np.linalg.norm(v)
            out.append({
                "id": f"{doc_id}:{i}", "seq": i, "text": f"needle{run}", "summary": "",
                "keywords": [], "tenant_id": None, "context": "",
                "embeddings": dict.fromkeys(props, v.tolist())})
        return out

    crowd, mine = f"crowd-{run}", f"mine-{run}"
    store.created += [crowd, mine]
    await store.save_document(crowd, "", ["s"], rows(crowd, 600, 0.1))
    await store.save_document(mine, "", ["s"], rows(mine, 12, 1.0))
    if hasattr(store, "_driver"):
        await asyncio.sleep(1.5)  # Neo4j's indexes are eventually consistent
    hits = await store.vector_search(channel, q.tolist(), 12, None, [mine])
    assert len(hits) == 12 and {h["doc_id"] for h in hits} == {mine}
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    text = await store.fulltext_search(f"needle{run}", 12, None, [mine])
    assert len(text) == 12 and {h["doc_id"] for h in text} == {mine}

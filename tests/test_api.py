"""The HTTP API end to end on the embedded store: real app, real lifecycle, real
files; only the embedding endpoint is replaced."""

import hashlib
from datetime import UTC, datetime

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from engram.config import get_settings  # noqa: E402
from engram.core import ingest as ingest_mod  # noqa: E402
from engram.core import search as search_mod  # noqa: E402
from engram.interfaces.main import app  # noqa: E402


def _embed(text: str) -> list[float]:
    """Bag of hashed words: texts sharing words are similar."""
    v = np.full(64, 0.01)
    for word in text.lower().replace(".", "").split():
        v[int(hashlib.md5(word.encode()).hexdigest(), 16) % 64] += 1
    return (v / np.linalg.norm(v)).tolist()


@pytest.fixture
def start(tmp_path, monkeypatch):
    async def embed_texts(client, texts):
        return [_embed(t) for t in texts]

    async def embed_text(client, text):
        return _embed(text)

    monkeypatch.setattr(ingest_mod, "embed_texts", embed_texts)
    monkeypatch.setattr(search_mod, "embed_text", embed_text)
    env = {
        "ENGRAM_MODE": "base", "STORE_BACKEND": "", "EMBEDDING_DIM": "64",
        "ENGRAMDB_PATH": str(tmp_path / "db.pickle"), "RERANKER_ENABLED": "false",
        "SPARSE_API_BASE": "", "SEARCH_PRESET": "", "ROUTER_STRATEGY": "",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    yield lambda: TestClient(app)
    get_settings.cache_clear()


def _add(client, text, **fields) -> str:
    resp = client.post("/documents", json={"text": text, "source": "test", **fields})
    assert resp.status_code == 200, resp.text
    return resp.json()["document_id"]


def _search(client, query, **fields) -> list[str]:
    resp = client.post("/search", json={"query": query, **fields})
    assert resp.status_code == 200, resp.text
    return [r["document_id"] for r in resp.json()["results"]]


def test_facts_are_superseded_and_survive_a_restart(start):
    key = "alice/employer"
    with start() as client:
        old = _add(client, "Alice works at Acme.", supersede_key=key)
        note = _add(client, "Alice likes tea.")
        then = datetime.now(UTC).isoformat()
        new = _add(client, "Alice works at Globex.", supersede_key=key)
        assert set(_search(client, "where does Alice work")) == {new, note}

    with start() as client:  # same files, new process state
        assert client.get("/health").json()["status"] == "ok"
        assert set(_search(client, "where does Alice work")) == {new, note}
        assert set(_search(client, "where does Alice work", as_of=then)) == {old, note}
        docs = {d["id"]: d for d in client.get("/documents").json()}
        assert docs[old]["superseded_by"] == new
        assert datetime.fromisoformat(docs[new]["created_at"]).tzinfo is not None
        assert client.delete(f"/documents/{old}").json()["deleted_chunks"] == 1
        assert _search(client, "Alice", as_of="2001-01-01") == []


def test_sources_scope_and_bad_input(start):
    with start() as client:
        for i in range(30):
            _add(client, f"The meeting about budget number {i}.")
        mine = client.post(
            "/documents", json={"text": "A different note on gardening.", "source": "me"}
        ).json()["document_id"]
        assert _search(client, "meeting about budget", sources="me") == [mine]
        assert _search(client, "meeting", sources=["nobody"]) == []
        # an empty list may read nothing; null, like leaving it out, everything
        assert _search(client, "meeting", sources=[]) == []
        assert _search(client, "meeting", tenant_id=[]) == []
        assert _search(client, "meeting", sources=None, tenant_id=None)
        bad = client.post("/search", json={"query": "x", "as_of": "yesterday"})
        assert bad.status_code == 422

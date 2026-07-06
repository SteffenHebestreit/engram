"""The /chunks/{id}/context endpoint honors the default-valid contract: a
superseded document's context is not surfaced unless include_invalidated is set.
Context is intra-document, so the gate is all-or-nothing on the anchor's doc."""

from engram.config import Settings
from engram.interfaces import main as main_mod


class _FakeStore:
    def __init__(self, rows, invalid=None):
        self._rows = rows
        self._invalid = set(invalid or ())
        self.reads: list[list[str]] = []

    async def fetch_context(self, chunk_id, before, after):
        return self._rows

    async def invalidated_documents(self, doc_ids):
        self.reads.append(list(doc_ids))
        return self._invalid & set(doc_ids)


def _rows(doc):
    # anchor (offset 0) plus one successor, both in the same document
    return [
        {"id": "c0", "doc_id": doc, "seq": 0, "offset": 0,
         "text": "t0", "summary": "", "keywords": []},
        {"id": "c1", "doc_id": doc, "seq": 1, "offset": 1,
         "text": "t1", "summary": "", "keywords": []},
    ]


def _use(monkeypatch, store):
    monkeypatch.setattr(main_mod.app.state, "store", store, raising=False)
    monkeypatch.setattr(main_mod, "get_settings", lambda: Settings())


async def test_context_of_a_superseded_doc_is_hidden_by_default(monkeypatch):
    store = _FakeStore(_rows("old"), invalid={"old"})
    _use(monkeypatch, store)
    resp = await main_mod.chunk_context("c0", before=1, after=1, include_invalidated=None)
    # the whole context belongs to the superseded doc -> surfaced empty, not 404
    assert resp.chunk_id == "c0"
    assert resp.chunks == []


async def test_context_of_a_valid_doc_passes_through(monkeypatch):
    store = _FakeStore(_rows("live"), invalid={"old"})
    _use(monkeypatch, store)
    resp = await main_mod.chunk_context("c0", before=1, after=1, include_invalidated=None)
    assert [c.chunk_id for c in resp.chunks] == ["c0", "c1"]


async def test_context_include_invalidated_skips_the_gate(monkeypatch):
    store = _FakeStore(_rows("old"), invalid={"old"})
    _use(monkeypatch, store)
    resp = await main_mod.chunk_context("c0", before=1, after=1, include_invalidated=True)
    # audit read: superseded context comes back AND the invalidation lookup is
    # skipped entirely (no wasted round trip)
    assert [c.chunk_id for c in resp.chunks] == ["c0", "c1"]
    assert store.reads == []

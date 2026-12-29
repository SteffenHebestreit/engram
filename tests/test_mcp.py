import httpx
import pytest

from engram.interfaces import mcp_server


class _Resp:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, payload, record):
        self._payload = payload
        self._record = record

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def post(self, url, json=None):
        self._record.append(("POST", url, json))
        return _Resp(self._payload)

    async def get(self, url, params=None):
        self._record.append(("GET", url, params))
        return _Resp(self._payload)


def _patch_client(monkeypatch, payload, record):
    monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: _FakeClient(payload, record))


async def test_proxy_search_posts_to_search(monkeypatch):
    record = []
    _patch_client(
        monkeypatch,
        {
            "results": [{"chunk_id": "x", "rerank_score": 0.9}],
            "top_rerank_score": 0.9,
            "score_gap": 0.42,
        },
        record,
    )
    out = await mcp_server.proxy_search("hello", top_k=5, preset="cheap")
    # the envelope (results + confidence signal) passes through, mirroring HTTP
    assert out == {
        "results": [{"chunk_id": "x", "rerank_score": 0.9}],
        "top_rerank_score": 0.9,
        "score_gap": 0.42,
    }
    method, url, body = record[0]
    assert method == "POST"
    assert url.endswith("/search")
    assert body == {"query": "hello", "top_k": 5, "tuning": {"preset": "cheap"}}


async def test_proxy_search_omits_optional_fields(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"results": []}, record)
    out = await mcp_server.proxy_search("q")
    assert record[0][2] == {"query": "q", "top_k": 8}  # no tuning key when no preset
    # a bare envelope still yields the confidence keys (null), so agents can rely
    # on their presence regardless of the server's response completeness
    assert out == {"results": [], "top_rerank_score": None, "score_gap": None}


async def test_proxy_chunk_context_gets_context(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"chunk_id": "c", "chunks": [{"chunk_id": "c"}]}, record)
    out = await mcp_server.proxy_chunk_context("c", before=1, after=3)
    assert out == [{"chunk_id": "c"}]
    method, url, params = record[0]
    assert method == "GET"
    assert url.endswith("/chunks/c/context")
    assert params == {"before": 1, "after": 3}
    await mcp_server.proxy_chunk_context("c", include_invalidated=True)
    assert record[1][2] == {"before": 2, "after": 2, "include_invalidated": True}


async def test_proxy_search_themes(monkeypatch):
    record = []
    _patch_client(monkeypatch, [{"id": "1", "title": "T"}], record)
    out = await mcp_server.proxy_search_themes("themes?", top_k=3)
    assert out == [{"id": "1", "title": "T"}]
    _, url, body = record[0]
    assert url.endswith("/communities/search")
    assert body == {"query": "themes?", "top_k": 3}


async def test_proxy_mark_used_posts_feedback(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"recorded": 2}, record)
    out = await mcp_server.proxy_mark_used("q", ["a", "b"], query_id="qid")
    assert out == {"recorded": 2}
    method, url, body = record[0]
    assert method == "POST"
    assert url.endswith("/feedback")
    assert body == {"query": "q", "used_chunk_ids": ["a", "b"], "query_id": "qid"}


async def test_proxy_mark_used_omits_query_id(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"recorded": 1}, record)
    await mcp_server.proxy_mark_used("q", ["a"])
    assert record[0][2] == {"query": "q", "used_chunk_ids": ["a"]}  # no query_id key


async def test_build_server_registers_tools():
    pytest.importorskip("mcp")  # only when the optional MCP dep is installed
    tools = {t.name: t for t in await mcp_server.build_server().list_tools()}
    assert set(tools) == {
        "search", "get_chunk_context", "list_documents", "search_themes",
        "mark_used", "add_document", "invalidate_document",
    }


async def test_proxy_add_document_sends_only_what_is_set(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"document_id": "d"}, record)
    await mcp_server.proxy_add_document("t", "s", supersede_key="k")
    method, url, body = record[0]
    assert method == "POST" and url.endswith("/documents")
    assert body == {"text": "t", "source": "s", "title": "", "supersede_key": "k"}


async def test_proxy_search_passes_as_of(monkeypatch):
    record = []
    _patch_client(monkeypatch, {"results": []}, record)
    await mcp_server.proxy_search("q", as_of="2026-03-01T00:00:00Z")
    assert record[0][2]["as_of"] == "2026-03-01T00:00:00Z"


@pytest.mark.parametrize("empty", [[], ""])
async def test_proxy_search_keeps_an_empty_scope(monkeypatch, empty):
    # dropping it would turn "may read nothing" into a search over everything
    record = []
    _patch_client(monkeypatch, {"results": []}, record)
    await mcp_server.proxy_search("q", tenant_id=empty, sources=empty)
    body = record[0][2]
    assert body["tenant_id"] == empty and body["sources"] == empty

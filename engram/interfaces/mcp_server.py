"""MCP server — expose engram's retrieval to agents (Model Context Protocol).

engram is a retrieval *tool*: agents (StarlingAI, Claude, ...) call it to pull
the most relevant document context, then write the answer themselves. This is a
thin Model Context Protocol adapter over engram's existing HTTP API, so any
MCP-speaking agent can plug engram in as a drop-in knowledge source. engram's
HTTP API can also be called directly — this is just the agent-tool front door.

Run (stdio):   python -m engram.mcp_server
Deps:          pip install -r requirements-mcp.txt    (the `mcp` package)
Config:        ENGRAM_API_BASE (default http://localhost:8088)

The HTTP-proxy helpers below carry the logic and are unit-tested directly; the
`mcp` dependency is only imported when the server is actually run.
"""

from __future__ import annotations

import os

import httpx

ENGRAM_API_BASE = os.environ.get("ENGRAM_API_BASE", "http://localhost:8088").rstrip("/")
_TIMEOUT = float(os.environ.get("ENGRAM_MCP_TIMEOUT", "120"))


async def proxy_search(
    query: str,
    top_k: int = 8,
    preset: str | None = None,
    tenant_id: str | list[str] | None = None,
    sources: str | list[str] | None = None,
    as_of: str | None = None,
) -> dict:
    body: dict = {"query": query}
    if top_k:
        body["top_k"] = top_k
    if preset:
        body["tuning"] = {"preset": preset}
    # an empty scope is passed on, not dropped: it means "nothing", not "everything"
    if tenant_id is not None:
        body["tenant_id"] = tenant_id
    if sources is not None:
        body["sources"] = sources
    if as_of:
        body["as_of"] = as_of
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(f"{ENGRAM_API_BASE}/search", json=body)
        resp.raise_for_status()
        # return the whole envelope, not just results[]: the response-level
        # retrieval-confidence signal (top_rerank_score / score_gap) is what lets
        # an agent decide whether to trust the top hits or re-query. Mirrors the
        # HTTP /search shape 1:1.
        payload = resp.json()
        return {
            "results": payload.get("results", []),
            "top_rerank_score": payload.get("top_rerank_score"),
            "score_gap": payload.get("score_gap"),
        }


async def proxy_chunk_context(
    chunk_id: str, before: int = 2, after: int = 2, include_invalidated: bool = False
) -> list[dict]:
    params: dict = {"before": before, "after": after}
    if include_invalidated:
        params["include_invalidated"] = True
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(
            f"{ENGRAM_API_BASE}/chunks/{chunk_id}/context",
            params=params,
        )
        resp.raise_for_status()
        return resp.json()["chunks"]


async def proxy_list_documents() -> list[dict]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.get(f"{ENGRAM_API_BASE}/documents")
        resp.raise_for_status()
        return resp.json()


async def proxy_search_themes(query: str, top_k: int = 5) -> list[dict]:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            f"{ENGRAM_API_BASE}/communities/search",
            json={"query": query, "top_k": top_k},
        )
        resp.raise_for_status()
        return resp.json()


async def proxy_mark_used(
    query: str, used_chunk_ids: list[str], query_id: str | None = None
) -> dict:
    body: dict = {"query": query, "used_chunk_ids": used_chunk_ids}
    if query_id:
        body["query_id"] = query_id
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(f"{ENGRAM_API_BASE}/feedback", json=body)
        resp.raise_for_status()
        return resp.json()


async def proxy_add_document(
    text: str,
    source: str,
    title: str = "",
    document_id: str | None = None,
    tenant_id: str | None = None,
    supersede_key: str | None = None,
) -> dict:
    optional = {
        "document_id": document_id,
        "tenant_id": tenant_id,
        "supersede_key": supersede_key,
    }
    body = {"text": text, "source": source, "title": title}
    body.update({k: v for k, v in optional.items() if v})
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(f"{ENGRAM_API_BASE}/documents", json=body)
        resp.raise_for_status()
        return resp.json()


async def proxy_invalidate_document(document_id: str) -> dict:
    async with httpx.AsyncClient(timeout=_TIMEOUT) as client:
        resp = await client.post(
            f"{ENGRAM_API_BASE}/documents/{document_id}/invalidate"
        )
        resp.raise_for_status()
        return resp.json()


def build_server():
    """Construct the MCP server (imports `mcp`; install requirements-mcp.txt)."""
    try:
        from mcp.server.mcpserver import MCPServer  # mcp 2.x
    except ImportError:
        from mcp.server.fastmcp import FastMCP as MCPServer  # the same class in 1.x

    server = MCPServer("engram")

    @server.tool()
    async def search(
        query: str,
        top_k: int = 8,
        preset: str | None = None,
        tenant_id: str | list[str] | None = None,
        sources: str | list[str] | None = None,
        as_of: str | None = None,
    ) -> dict:
        """Search the document knowledge base for passages relevant to a query.

        Returns an envelope: `results` is the ranked chunks, each with its text,
        source document id, and score provenance (retrieval / median /
        graph-proximity / rerank scores that explain why it was retrieved). Use
        these to gather grounding context to answer a question from the documents.

        The envelope also carries a retrieval-confidence signal you can threshold
        to decide whether to trust the top hits or re-query: `top_rerank_score`
        (the best hit's absolute relevance — scale is reranker-specific, compare
        within one deployment) and `score_gap` (the normalized margin between the
        top two hits in [0, 1]; ~1 = a clear winner, ~0 = the top hits are
        indistinguishable; null with fewer than three results).

        `preset` optionally trades cost vs quality: "cheap" | "balanced" |
        "max_quality". `tenant_id` scopes the search: one tenant's documents, or a
        LIST of scopes readable together — e.g. an agent's private scope plus its
        swarm's shared scope, ["swarm1:alice", "swarm1:shared"] (omit for an
        unscoped knowledge base). `sources` restricts instead by the documents'
        reference-counted source tokens (one token or a list, e.g.
        ["session:abc", "user:alice"]) — the document-level scope filter for a
        shared corpus; composes with tenant_id (AND). To search everything leave
        both out: an empty list or string finds nothing.

        `as_of` (ISO 8601, e.g. "2026-03-01T00:00:00Z") searches the knowledge base
        as it was at that moment, including facts that were superseded since. Omit
        it for the current state.
        """
        return await proxy_search(query, top_k, preset, tenant_id, sources, as_of)

    @server.tool()
    async def get_chunk_context(
        chunk_id: str, before: int = 2, after: int = 2, include_invalidated: bool = False
    ) -> list[dict]:
        """Fetch the passages immediately before and after a chunk (by its id),
        for more surrounding context around a search result. For a chunk found with
        `as_of`, set `include_invalidated`: its document may be superseded by now,
        and the result would be empty."""
        return await proxy_chunk_context(chunk_id, before, after, include_invalidated)

    @server.tool()
    async def list_documents() -> list[dict]:
        """List the documents currently in the knowledge base (id, title, sources,
        chunk count)."""
        return await proxy_list_documents()

    @server.tool()
    async def search_themes(query: str, top_k: int = 5) -> list[dict]:
        """For broad, corpus-wide "what are the main themes about X?" questions:
        rank the document collection's theme/community reports against the query
        and return the top theme summaries (requires the community layer to have
        been built)."""
        return await proxy_search_themes(query, top_k)

    @server.tool()
    async def mark_used(
        query: str, used_chunk_ids: list[str], query_id: str | None = None
    ) -> dict:
        """Report which chunk ids you actually grounded your answer on for a query
        (implicit-relevance feedback). Call this after answering, with the
        chunk_ids from `search` results you actually used. engram records the
        positives to learn which retrievals matter — improving future ranking."""
        return await proxy_mark_used(query, used_chunk_ids, query_id)

    @server.tool()
    async def add_document(
        text: str,
        source: str,
        title: str = "",
        document_id: str | None = None,
        tenant_id: str | None = None,
        supersede_key: str | None = None,
    ) -> dict:
        """Store a document or a fact worth remembering, so later searches find it.

        `source` says where it came from (a file, a conversation id, a user); the
        document is kept until its last source is removed. Storing identical text
        again only adds the source.

        Set `supersede_key` when the text states the CURRENT value of something
        that changes, naming that thing, e.g. "user:alice/employer". The previous
        document with the same key stops appearing in searches (it stays readable
        via search's `as_of`). Always use the same key for the same thing; leave it
        out for text that adds to what is known instead of replacing it.

        `document_id` re-stores a known document under its own id, replacing its
        old version. `tenant_id` puts it in one scope (see search)."""
        return await proxy_add_document(
            text, source, title, document_id, tenant_id, supersede_key
        )

    @server.tool()
    async def invalidate_document(document_id: str) -> dict:
        """Mark a document as superseded/no longer valid (the memory supersession
        write). Use when you learn a stored fact is outdated — e.g. a newer
        document contradicts it. Non-destructive: the document stays stored for
        audit, but searches stop surfacing it by default. Re-ingesting the same
        document id reinstates it."""
        return await proxy_invalidate_document(document_id)

    return server


def main() -> None:
    build_server().run()  # stdio transport


if __name__ == "__main__":
    main()

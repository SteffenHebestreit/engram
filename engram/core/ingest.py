import asyncio
import hashlib
import time
from typing import TYPE_CHECKING

import httpx

from ..config import get_settings
from .channels import get_channel_source, resolve_vector_channels
from .chunking import get_chunker
from .embeddings import embed_texts
from .llm import ExtractionResult, generate_chunk_context, get_extractor
from .registry import supports

if TYPE_CHECKING:
    from ..stores.store import Store


def compute_document_id(
    text: str,
    explicit: str | None = None,
    tenant_id: str | None = None,
    supersede_key: str | None = None,
) -> str:
    """Stable identifier for a document.

    A caller can pass its own `document_id` (its existing handle for the doc in
    whatever "context" it tracks); otherwise the id is the SHA-256 of the text,
    so the same content always maps to the same id. Either way the id is
    *recomputable*, so the document can be deleted later without having stored
    the value we returned — and re-ingesting the same document replaces it
    instead of creating a duplicate.

    When `tenant_id` is set the id is namespaced to that tenant (`tenant:base`).
    Without this, two tenants ingesting identical content would map to one
    content-addressed id (a cross-tenant existence oracle, and one tenant's chunks
    would silently absorb the other's), and two tenants reusing the same explicit
    `document_id` would collide — the second ingest would delete and replace the
    first tenant's document. Namespacing keeps each tenant's id space disjoint, so
    the recompute-to-delete story still holds (pass the same `tenant_id`).

    A `supersede_key` is hashed along with the text: "Berlin" as Alice's city and as
    Bob's are two statements, and replacing one must not touch the other.
    """
    base = ""
    if explicit:
        base = explicit.strip()
    if not base:
        key = (supersede_key or "").strip()
        content = f"{key}\x1f{text}" if key else text
        base = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if tenant_id:
        return f"{tenant_id}:{base}"
    return base


def _namespaced_key(key: str | None, tenant_id: str | None) -> str | None:
    """The stored form of a supersede key: disjoint per tenant (the separator
    cannot occur in sane ids, unlike ":")."""
    key = (key or "").strip()
    if not key:
        return None
    return f"{tenant_id or ''}\x1f{key}"


async def ingest_document(
    store: "Store",
    http: httpx.AsyncClient,
    text: str,
    title: str = "",
    source: str = "",
    document_id: str | None = None,
    tenant_id: str | None = None,
    supersede_key: str | None = None,
) -> tuple[str, int, list[str]]:
    """Full ingestion pipeline: chunk -> LLM metadata -> 3x embeddings -> graph.

    Returns (document_id, chunk_count, distinct keywords). A non-empty `source`
    is required: every document is reference-counted by the sources that pulled
    it in, so it can always be cleaned up (no document can sit unreferenced and
    leave chunks orphaned). Re-ingesting the same id replaces the previous
    version (its chunks, edges and orphaned keywords are removed first).

    `supersede_key` names the one thing this document states the current value of
    ("user:alice/employer"). Every other valid document with the same key (within
    the tenant) is then marked superseded by this one — deterministic, no LLM and
    no similarity threshold, which cannot tell an update from a paraphrase.
    """
    source = source.strip()
    if not source:
        raise ValueError("a non-empty source is required")

    settings = get_settings()
    doc_id = compute_document_id(text, document_id, tenant_id, supersede_key)
    content_addressed = document_id is None
    key = _namespaced_key(supersede_key, tenant_id)
    if key and not supports(store, "supersede_documents"):
        raise NotImplementedError("this store does not support supersede_key")

    existing = await store.get_document(doc_id)
    if key and content_addressed and existing is not None:
        # a statement made before. If it is not the current one, it gets a new id
        # ("<id>@<time>"): saving over the old document would erase the period in
        # which it was valid, and with it the history `as_of` reads
        current = [
            d for d in await store.documents_with_key(key)
            if d == doc_id or d.startswith(f"{doc_id}@")
        ]
        doc_id = current[0] if current else f"{doc_id}@{time.time_ns():x}"
        existing = await store.get_document(doc_id)
    # tenant ids may themselves contain ":" ("swarm1:alice"), so two tenants can
    # still arrive at one namespaced id. Never let one replace the other's document.
    # (Without chunks, after an ingest that broke off, its tenant is not known.)
    if (
        existing is not None
        and existing["chunk_count"]
        and existing.get("tenant_id", tenant_id) != tenant_id
    ):
        raise ValueError(f"document id {doc_id!r} belongs to another tenant")
    # a new version of a keyed document stays its key's statement
    if existing is not None and key is None:
        key = existing.get("supersede_key")

    # fast path: the same content is already ingested (the id is the text hash),
    # so the chunks are identical — just register this source instead of
    # re-chunking and re-embedding. Multiple sources can reference one document;
    # its nodes are only deleted once the last source is removed.
    # EXCEPT if the document was invalidated/superseded: re-ingesting the identical
    # content re-asserts it, so fall through to the full delete+save path (which
    # clears the invalidated_at marker) instead of the fast path that only
    # registers the source — otherwise the documented "re-ingest reinstates" fails.
    if existing is not None and content_addressed:
        if not await store.invalidated_documents([doc_id]):
            await store.add_document_source(doc_id, source)
            if key:
                await store.supersede_documents(doc_id, key)
            return doc_id, existing["chunk_count"], existing["keywords"]

    chunker = get_chunker(settings.chunk_strategy)
    chunks = chunker(text, settings)
    if not chunks:
        raise ValueError("no chunks produced from input text")

    channels = resolve_vector_channels(settings)
    embedding_props = [ch.embedding_prop for ch in channels]

    # incremental re-ingest: reuse the stored vectors + metadata of any chunk
    # whose text is byte-identical to one in this document's previous version,
    # so only changed chunks pay for fresh LLM extraction + embedding. Only reuse
    # a chunk that has a vector for every active channel.
    reuse: dict[str, dict] = {}
    if existing is not None and settings.reuse_unchanged_chunks:
        for old in await store.fetch_document_chunks(doc_id, embedding_props):
            if all(old["embeddings"].get(p) is not None for p in embedding_props):
                reuse.setdefault(old["text"], old)

    extractor = get_extractor(settings.metadata_extractor)
    semaphore = asyncio.Semaphore(max(1, settings.extraction_concurrency))

    async def extract(chunk: str):
        async with semaphore:
            return await extractor(http, chunk)

    # extract metadata only for chunks that are not being reused
    fresh_idx = [i for i, c in enumerate(chunks) if c not in reuse]
    fresh_set = set(fresh_idx)
    fresh_meta = await asyncio.gather(*(extract(chunks[i]) for i in fresh_idx))
    fresh_meta_by_idx = dict(zip(fresh_idx, fresh_meta, strict=False))

    metadata = [
        fresh_meta_by_idx[i]
        if i in fresh_set
        else ExtractionResult(
            keywords=reuse[c]["keywords"] or [],
            summary=reuse[c]["summary"] or "",
            # keep the doc-situating context so a reused chunk's stored content
            # vector (which baked it in) stays consistent with the contextual BM25
            # index — otherwise reuse silently rewrites context to "".
            context=reuse[c].get("context", ""),
        )
        for i, c in enumerate(chunks)
    ]

    # Contextual Retrieval (opt-in): the LLM writes a short document-situating
    # context per fresh chunk, attached to its metadata so the `contextual_content`
    # channel source prepends it before embedding. The whole document is the
    # shared prefix across a doc's chunk calls (prompt-cache friendly). Degrades
    # to no context for a chunk when the LLM is unavailable; reused chunks keep
    # the context already baked into their stored vector.
    if settings.contextual_retrieval_enabled and fresh_idx:

        async def _context(i: int) -> tuple[int, str]:
            async with semaphore:
                return i, await generate_chunk_context(http, text, chunks[i])

        for i, ctx in await asyncio.gather(*(_context(i) for i in fresh_idx)):
            if ctx:
                metadata[i]["context"] = ctx

    # one independent embedding space per active vector channel; embed only the
    # non-reused chunks per channel, then splice the reused vectors back by index.
    # The passage-side instruction (empty by default) is prepended for
    # instruction-tuned embedders; it is part of the schema signature so reused
    # vectors were embedded with the same prefix.
    passage_prefix = settings.passage_instruction

    async def channel_vectors(ch) -> list:
        inputs = get_channel_source(ch.source)(chunks, metadata)
        fresh = await embed_texts(http, [passage_prefix + inputs[i] for i in fresh_idx])
        fresh_by_idx = dict(zip(fresh_idx, fresh, strict=False))
        return [
            fresh_by_idx[i]
            if i in fresh_set
            else reuse[c]["embeddings"][ch.embedding_prop]
            for i, c in enumerate(chunks)
        ]

    channel_embs = await asyncio.gather(*(channel_vectors(ch) for ch in channels))

    # optional BGE-M3 learned-sparse term weights per chunk (opt-in). Computed
    # over the chunk content text — the same text the query sparse vector is
    # matched against at search time — and folded into the fused score there as
    # an exact-term signal. Fresh chunks only; unchanged chunks reuse their
    # stored weights, like the dense vectors. Degrades to None (no sparse stored)
    # when the endpoint is down, so it never blocks ingest.
    sparse_by_seq: list[dict | None] = [None] * len(chunks)
    if settings.sparse_enabled:
        from .embeddings import embed_sparse_texts

        fresh_sparse = await embed_sparse_texts(http, [chunks[i] for i in fresh_idx])
        # reused (unchanged) chunks ALWAYS keep their stored weights; only fresh
        # chunks depend on the endpoint. Guard against wiping reused chunks' sparse
        # when the endpoint is down (fresh_sparse None) — build the splice either
        # way, fresh chunks getting None only when the call actually failed.
        fresh_sparse_by_idx = dict(zip(fresh_idx, fresh_sparse, strict=False)) if fresh_sparse else {}
        sparse_by_seq = [
            fresh_sparse_by_idx.get(i)
            if i in fresh_set
            else reuse[c].get("sparse_weights")
            for i, c in enumerate(chunks)
        ]

    # memory write-path (M1): link a fresh chunk that is a near-duplicate of an
    # existing chunk in *another* document to its canonical (non-destructive — the
    # chunk is still stored). Reuses the store's nearest_chunks primitive over the
    # content vector; opt-in. Reused (byte-identical) chunks are skipped.
    near_dup_by_seq: list[str | None] = [None] * len(chunks)
    if settings.dedup_enabled:
        content_ci = next(
            (i for i, ch in enumerate(channels) if ch.embedding_prop == "content_embedding"),
            0,
        )
        content_vecs = channel_embs[content_ci]

        async def _nearest(i: int) -> tuple[int, str | None]:
            near = await store.nearest_chunks(
                content_vecs[i],
                settings.dedup_candidate_k,
                settings.dedup_cosine_threshold,
                exclude_doc_id=doc_id,
                tenant_id=tenant_id,
            )
            return i, (near[0]["id"] if near else None)

        for i, canonical in await asyncio.gather(*(_nearest(i) for i in fresh_idx)):
            near_dup_by_seq[i] = canonical

    chunk_rows = [
        {
            "id": f"{doc_id}:{seq}",
            "seq": seq,
            "text": chunks[seq],
            "summary": metadata[seq].summary,
            "keywords": metadata[seq].keywords,
            "embeddings": {
                ch.embedding_prop: channel_embs[ci][seq]
                for ci, ch in enumerate(channels)
            },
            "sparse_weights": sparse_by_seq[seq],
            "near_dup_of": near_dup_by_seq[seq],
            "tenant_id": tenant_id,
            # Contextual Retrieval: the doc-situating context (empty unless the
            # feature is on) is stored so it can be indexed for contextual BM25,
            # in addition to being prepended to the content embedding above.
            "context": metadata[seq].context,
        }
        for seq in range(len(chunks))
    ]

    # union this source into the document's reference set, preserving any
    # sources from a previous version we're about to replace
    sources = sorted(set(existing["sources"] if existing else []) | {source})

    # idempotent re-ingest: drop any previous version of this id (chunks,
    # edges, orphaned keywords) right before writing the new one, so a
    # re-ingested document never leaves stale nodes behind
    # (a store that swaps versions atomically does this inside save_document)
    if existing is not None and not getattr(store, "replaces_on_save", False):
        await store.delete_document(doc_id)
    await store.save_document(doc_id, title, sources, chunk_rows)
    # only once the new version is stored: a failed ingest supersedes nothing
    if key:
        await store.supersede_documents(doc_id, key)

    all_keywords = sorted({kw.lower() for m in metadata for kw in m.keywords})
    return doc_id, len(chunks), all_keywords

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import httpx
import numpy as np

from ..config import get_settings
from .channels import resolve_vector_channels

if TYPE_CHECKING:
    from ..config import Settings
    from ..stores.store import Store
from .embeddings import embed_sparse_text, embed_text, embed_texts
from .llm import generate_hypothetical_answer
from .models import SearchResult
from .pipeline import get_expander, get_fusion, get_proximity
from .presets import apply_preset
from .registry import supports
from .rerank import get_reranker
from .routing import get_router
from .scopes import source_scopes, tenant_scopes
from .scoring import (
    autocut,
    median_proximity_scores,
    mmr_select,
    numeric_conflict,
    recency_blend,
    recency_decay,
    sparse_scores,
)

log = logging.getLogger(__name__)


async def search(
    store: "Store",
    http: httpx.AsyncClient,
    query: str,
    top_k: int | None = None,
    tuning: dict | None = None,
    tenant_id: str | list[str] | None = None,
    sources: str | list[str] | None = None,
    as_of: datetime | None = None,
) -> list[SearchResult]:
    """Search pipeline:

    1. embed the query (with HyDE opted in, short queries blend in the
       embedding of an LLM-written hypothetical answer), hit the vector index of
       every active channel (by default one, over the content) plus the fulltext
       index as a lexical channel
    2. DBSF-normalize each channel and fuse as a convex combination, so a
       chunk corroborated by several channels outranks a single-channel hit
    3. expand the top seeds along the directional NEXT_CHUNK chain and via
       shared keywords; graph proximity is a per-hop decay from the seeds
    4. score every candidate by proximity to the median of the result set and
       fuse retrieval, median and graph proximity into a total value
    5. pick the rerank shortlist with MMR so near-duplicate neighbours don't
       crowd out other relevant regions
    6. rerank, sort by reranker score and autocut after the first score cliff

    With `tenant_id` — one scope or a scope SET (e.g. an agent's private scope plus
    its swarm's shared scope, `["swarm1:alice", "swarm1:shared"]`) — every
    chunk-surfacing read is restricted to those scopes for 0% cross-scope leakage:
    the dense + fulltext channels filter in-scan (set membership, the same
    equality-class check as single-tenant reads), and the graph siblings (which
    can reach another scope's chunk via a shared keyword) are filtered here before
    they enter the pool. `None` = unscoped search; an empty list = no results.

    With `sources` — one source token or a set (e.g. `["session:abc", "user:alice"]`)
    — the search is restricted to documents whose reference-counted `sources`
    array intersects the set: the DOCUMENT-level scope filter for callers that
    share one corpus across source tokens instead of stamping tenants at ingest.
    Resolved once to a document-id set (Store.source_document_ids), applied by
    every chunk-surfacing read and the sibling gate, and composed with the
    tenant filter (AND). No matching documents, or an empty list = no results
    (fail-closed).

    With `as_of` the search sees the documents that were stored and still valid at
    that instant, resolved to the same document-id filter. It decides validity on
    its own, so the default-valid pruning (which means "valid now") is off.
    """
    started = time.perf_counter()
    base = get_settings()
    # adaptive routing: when enabled and the caller didn't name its own preset,
    # a router classifies the query and picks the preset (pipeline shape). An
    # explicit per-request preset always wins, so routing never overrides it.
    route = None
    default_preset = base.search_preset
    if base.router_strategy and not (tuning and tuning.get("preset")):
        route, default_preset = get_router(base.router_strategy)(query, base)
    # resolve the preset (router/env default or tuning["preset"]) into concrete
    # overrides, with explicit per-request fields winning, then validate
    settings = base.tuned(apply_preset(tuning, default_preset))
    final_top_k = top_k or settings.final_top_k

    # bi-temporal stage 1 (default-valid reads): whether this search prunes chunks
    # of superseded documents. Computed once here and reused at the pool filter and
    # the memory-boost gate. getattr: a custom Store predating invalidation keeps
    # working (the method is absent -> never filters).
    invalidated_read = getattr(store, "invalidated_documents", None)
    default_valid_filter = (
        not settings.include_invalidated
        and invalidated_read is not None
        and as_of is None
    )

    # the invalidation filter runs POST-pool, so a channel whose top_k_per_index
    # are all superseded would yield no valid candidates. Over-fetch each channel
    # by invalidation_overfetch so the valid replacement survives the prune. Off
    # (1) by default -> byte-identical fetch depth; engages only for a corpus that
    # both uses supersession and tunes the guard up.
    per_index = settings.top_k_per_index
    if default_valid_filter and settings.invalidation_overfetch > 1:
        per_index *= settings.invalidation_overfetch

    # document-level source scope-set: resolve the sources to a document-id set
    # ONCE, then every chunk-surfacing read applies a plain id-membership filter
    # (same shape as the tenant filter, so they compose). No matching documents
    # means nothing is readable — return empty rather than fall back to an
    # unscoped read (fail-closed). The same goes for an empty scope list.
    scopes = tenant_scopes(tenant_id)
    src = source_scopes(sources)
    doc_ids: list[str] | None = None
    if src is not None:
        doc_ids = await store.source_document_ids(src) if src else []
    if as_of is not None:
        if not supports(store, "documents_valid_at"):
            raise NotImplementedError("this store does not support as_of")
        at = as_of if as_of.tzinfo else as_of.replace(tzinfo=UTC)
        valid_then = await store.documents_valid_at(at.timestamp())
        if doc_ids is None:
            doc_ids = valid_then
        else:
            in_scope = set(doc_ids)
            doc_ids = [d for d in valid_then if d in in_scope]
    if scopes == [] or (doc_ids is not None and not doc_ids):
        return []
    allowed_docs = set(doc_ids) if doc_ids is not None else None
    # pass the filter only when active: unfiltered reads stay byte-identical for
    # pre-sources Store implementations, and a sources-scoped search against one
    # fails loudly (TypeError) instead of silently returning unscoped results
    doc_kw: dict = {"doc_ids": doc_ids} if doc_ids is not None else {}

    # the lexical channel only needs the raw query text, so it runs while the
    # query embedding is computed — which can take a while when HyDE adds an
    # LLM round trip
    fulltext_task = asyncio.create_task(
        store.fulltext_search(query, per_index, tenant_id, **doc_kw)
    )
    try:
        query_emb = await _query_embedding(http, query, settings)
    except Exception:
        # embedding endpoint unreachable: degrade to fulltext-only search rather
        # than breaking. The vector channels are skipped; the lexical channel
        # plus the graph/median/rerank stages still run on the chunk embeddings
        # already stored in Neo4j.
        log.warning("embedding endpoint unavailable; falling back to fulltext-only search")
        query_emb = None
    except BaseException:
        # genuine cancellation / interpreter shutdown: don't swallow it
        fulltext_task.cancel()
        raise

    # no query embedding -> no vector channels; the lexical channel carries it
    # a channel weighted 0 is not read at all: its hits could only displace others
    # from the rerank shortlist
    channels = [
        ch for ch in resolve_vector_channels(settings)
        if query_emb is not None and ch.weight > 0
    ]
    *channel_hits, fulltext_hits = await asyncio.gather(
        *(
            store.vector_search(ch, query_emb, per_index, tenant_id, **doc_kw)
            for ch in channels
        ),
        fulltext_task,
    )

    # default-valid reads: drop hits of superseded documents, and read deeper where
    # they crowded valid ones out of a channel's top-k (every version of an updated
    # fact sits next to the current one, so a long history would hide it)
    invalidated: set[str] = set()
    checked: set[str] = set()
    if default_valid_filter:
        reads = [
            lambda k, scope=doc_kw, ch=ch: store.vector_search(
                ch, query_emb, k, tenant_id, **scope
            )
            for ch in channels
        ]
        reads.append(
            lambda k, scope=doc_kw: store.fulltext_search(query, k, tenant_id, **scope)
        )

        async def valid_scope() -> dict | None:
            """The scope narrowed to the documents valid now."""
            if not supports(store, "documents_valid_at"):
                return None
            valid = await store.documents_valid_at(_END_OF_TIME)
            if allowed_docs is not None:
                valid = [d for d in valid if d in allowed_docs]
            return {"doc_ids": valid}

        *channel_hits, fulltext_hits = await _drop_invalidated(
            [*channel_hits, fulltext_hits],
            reads,
            valid_scope,
            invalidated_read,
            per_index,
            settings.top_k_per_index,
            invalidated,
            checked,
        )

    # fuse the channel hit lists into a candidate pool with retrieval scores
    # (default: DBSF-normalize each channel, then convex-combine so a chunk
    # corroborated by several channels outranks a single-channel hit)
    candidates = get_fusion(settings.fusion_strategy)(
        list(channel_hits),
        channels,
        fulltext_hits,
        settings.fulltext_channel_weight,
        settings,
    )

    if not candidates:
        return []

    # graph expansion around the strongest seeds
    seeds = sorted(candidates.values(), key=lambda c: c["retrieval_score"], reverse=True)
    seeds = seeds[: settings.seed_count]
    seed_scores = {s["id"]: s["retrieval_score"] for s in seeds}

    siblings = await get_expander(settings.expander_strategy)(
        store, list(seed_scores), settings
    )

    # graph expansion can cross scopes: a HAS_KEYWORD sibling (or any sibling row)
    # may belong to another tenant/scope. The seeds are already scope-filtered, but
    # the siblings are not — drop any outside the caller's scope set before they
    # enter the pool (the final isolation gate on the graph path). Same membership
    # test as the in-scan filters, so siblings cannot bypass the scope boundary.
    if scopes is not None:
        siblings = [s for s in siblings if s.get("tenant_id") in scopes]
    # same final gate for the document-level source filter: a sibling reached
    # via a shared keyword may belong to an out-of-scope document
    if allowed_docs is not None:
        siblings = [s for s in siblings if s.get("doc_id") in allowed_docs]

    # graph proximity per sibling (parallel to `siblings`): per-hop decay from
    # the seeds (the only built-in — see engram/core/pipeline.py PROXIMITIES)
    proximities = await get_proximity(settings.graph_proximity_mode)(
        store, list(seed_scores), siblings, settings
    )

    for sib, proximity in zip(siblings, proximities, strict=False):
        # total value a sibling inherits: seed score scaled by graph proximity
        score = seed_scores[sib["seed_id"]] * proximity
        existing = candidates.get(sib["id"])
        if existing is None:
            candidates[sib["id"]] = {
                **sib,
                "retrieval_score": score,
                "graph_proximity": proximity,
                "graph_distance": sib["distance"],
                "origin": f"sibling:{sib['via']}:{sib['direction']}",
                "channels": [f"graph:{sib['via']}"],
            }
            continue
        # already pooled (direct hit or sibling of another seed): keep the
        # best score and the closest graph relation independently
        if score > existing["retrieval_score"]:
            existing["retrieval_score"] = score
        if proximity > existing["graph_proximity"]:
            existing["graph_proximity"] = proximity
        # credit the graph reach in the provenance even when a retrieval channel
        # also surfaced this chunk (so attribution counts graph's contribution)
        existing.setdefault("channels", []).append(f"graph:{sib['via']}")
        if existing["origin"].startswith("sibling:") and sib["distance"] < existing["graph_distance"]:
            existing["graph_distance"] = sib["distance"]
            existing["origin"] = f"sibling:{sib['via']}:{sib['direction']}"

    pool = list(candidates.values())

    # the same default-valid rule for what the graph added: siblings can belong to
    # documents no channel surfaced. Nothing is deleted (audit trail intact);
    # include_invalidated=True (tunable) restores them for audit-style reads.
    if default_valid_filter:
        unseen = {c["doc_id"] for c in pool} - checked
        if unseen:
            invalidated |= await invalidated_read(sorted(unseen))
        if invalidated:
            pool = [c for c in pool if c["doc_id"] not in invalidated]

    # memory write-path (M1): collapse near-duplicate clusters so a re-ingested
    # paraphrase flood can't crowd distinct material out of the shortlist. Opt-in;
    # non-destructive (the duplicate chunks still exist, just not surfaced twice).
    if settings.dedup_enabled:
        pool = await _collapse_near_dups(store, pool)

    # optional learned-sparse (BGE-M3 lexical) re-scoring of the candidate pool:
    # an exact-term signal that dense pooling smooths away (rare entities, IDs,
    # numbers). Opt-in and degrades to all-zeros when off / endpoint down.
    sparse_pool_scores = await _sparse_pool_scores(store, http, query, pool, settings)

    # proximity to the median of the whole result set; outliers score low
    median_scores = median_proximity_scores([c["content_embedding"] for c in pool])
    for cand, median_score, sparse_score in zip(pool, median_scores, sparse_pool_scores, strict=False):
        cand["median_score"] = median_score
        # sparse is a re-scoring signal over the existing pool, not a retrieval
        # channel — it doesn't *surface* candidates, so its contribution lives in
        # `sparse_score`, not in `channels` (which is retrieval provenance)
        cand["sparse_score"] = sparse_score
        cand["fused_score"] = (
            settings.retrieval_weight * cand["retrieval_score"]
            + settings.median_weight * median_score
            + settings.graph_proximity_weight * cand["graph_proximity"]
            + settings.sparse_weight * sparse_score
        )

    # MMR shortlist: overlapping/adjacent chunks carry near-identical content,
    # so pure top-k by fused score would feed the reranker redundant text
    picked = mmr_select(
        [c["fused_score"] for c in pool],
        [c["content_embedding"] for c in pool],
        settings.rerank_top_k,
        settings.mmr_lambda,
    )
    shortlist = [pool[i] for i in picked]

    # agent-memory boost (the learning side of /feedback): surface chunks that were
    # *used* for similar past queries into the rerank shortlist, so retrieval
    # improves from real usage over time — a stateful signal a stateless RAG
    # pipeline structurally cannot produce. This is a RECALL mechanism (it injects
    # candidates the base retrieval may have ranked too low to shortlist); the
    # cross-encoder still judges final relevance, so it can't inflate an irrelevant
    # hit. Opt-in; needs feedback recorded with query embeddings (memory_candidates
    # returns [] otherwise, so this is a no-op for backends/stores without memory).
    if settings.memory_boost_enabled and query_emb is not None:
        mem_hits = await store.memory_candidates(
            query_emb,
            settings.memory_boost_min_sim,
            settings.memory_boost_max_neighbors,
            tenant_id,
            **doc_kw,
        )
        in_shortlist = {c["id"] for c in shortlist}
        # memory hits bypass the pool, so apply the same default-valid gate here
        # (a superseded doc must not resurface via remembered usage)
        mem_docs = {h["doc_id"] for h in mem_hits} - invalidated
        if mem_docs and default_valid_filter:
            mem_docs -= await invalidated_read(sorted(mem_docs))
        mem_hits = [h for h in mem_hits if h["doc_id"] in mem_docs]
        for hit in mem_hits:
            if hit["id"] in in_shortlist:
                # already shortlisted — just credit the memory provenance + score
                for c in shortlist:
                    if c["id"] == hit["id"]:
                        c["memory_score"] = hit["memory_score"]
                        c.setdefault("channels", []).append("memory")
                        break
                continue
            ms = hit["memory_score"]
            shortlist.append({
                **hit,
                "retrieval_score": ms * settings.memory_boost_weight,
                "graph_proximity": 0.0,
                "graph_distance": 0,
                "median_score": 0.0,
                "sparse_score": 0.0,
                "memory_score": ms,
                "fused_score": ms * settings.memory_boost_weight,
                "origin": "memory",
                "channels": ["memory"],
                "near_dup_of": hit.get("near_dup_of"),
            })
            in_shortlist.add(hit["id"])

    rerank_scores = None
    if settings.reranker_enabled:
        reranker = get_reranker(settings.reranker_strategy)
        rerank_scores = await reranker(http, query, [c["text"] for c in shortlist])
    rerank_fallback = rerank_scores is None
    if rerank_fallback:
        # reranker unavailable or disabled: degrade to the fused score as the
        # final signal rather than failing the whole search (cf. HyDE / sparse)
        log.warning("reranker unavailable or disabled; falling back to fused score")
        rerank_scores = [c["fused_score"] for c in shortlist]
    for cand, score in zip(shortlist, rerank_scores, strict=False):
        cand["rerank_score"] = score
        cand["recency_score"] = 0.0

    # recency / temporal decay (opt-in, the agent-memory signal): blend an
    # exponential recency factor on each candidate's document age into the final
    # ordering, so among similarly-relevant results the newer ones rank higher.
    # Applied AFTER reranking, so it is an orthogonal signal the cross-encoder
    # can't overwrite. The ranking key is the blend; pure relevance otherwise.
    rank_scores = list(rerank_scores)
    if settings.recency_enabled and shortlist:
        ages = await store.get_chunk_recency([c["id"] for c in shortlist])
        if ages:
            half_life = settings.recency_half_life_days * 86400.0
            recency = [
                recency_decay(ages[c["id"]], half_life) if c["id"] in ages else 0.5
                for c in shortlist
            ]
            rank_scores = recency_blend(rerank_scores, recency, settings.recency_weight)
            for cand, rec in zip(shortlist, recency, strict=False):
                cand["recency_score"] = rec
    for cand, rank in zip(shortlist, rank_scores, strict=False):
        cand["_rank_score"] = rank
    shortlist.sort(key=lambda c: c["_rank_score"], reverse=True)

    final = shortlist[:final_top_k]
    if settings.autocut_enabled:
        keep = autocut(
            [c["_rank_score"] for c in final],
            settings.autocut_min_keep,
            settings.autocut_min_gap,
        )
        final = final[:keep]

    # one structured diagnostics line per search (visible at LOG_LEVEL=DEBUG)
    log.debug(
        "search done: route=%s query_words=%d embed_fallback=%s candidates=%d "
        "shortlist=%d rerank_fallback=%s results=%d elapsed_ms=%.1f",
        route or "-",
        len(query.split()),
        query_emb is None,
        len(candidates),
        len(shortlist),
        rerank_fallback,
        len(final),
        (time.perf_counter() - started) * 1000.0,
    )

    return [
        SearchResult(
            chunk_id=c["id"],
            document_id=c["doc_id"],
            text=c["text"],
            summary=c["summary"] or "",
            keywords=c["keywords"] or [],
            origin=c["origin"],
            channels=sorted(set(c.get("channels", []))),
            near_dup_of=c.get("near_dup_of"),
            graph_distance=c["graph_distance"],
            graph_proximity=round(c["graph_proximity"], 4),
            retrieval_score=round(c["retrieval_score"], 4),
            median_score=round(c["median_score"], 4),
            sparse_score=round(c.get("sparse_score", 0.0), 4),
            fused_score=round(c["fused_score"], 4),
            rerank_score=round(c["rerank_score"], 4),
            recency_score=round(c.get("recency_score", 0.0), 4),
        )
        for c in final
    ]


# how much deeper than asked a channel is read to get past superseded hits, before
# the read is restricted to valid documents instead (which costs listing them all)
_MAX_REFETCH = 16
# whatever is still valid here is valid now, by any clock (9999-12-31)
_END_OF_TIME = 253_402_214_400.0


async def _drop_invalidated(
    hit_lists: list[list[dict]],
    reads: list[Callable[..., Awaitable[list[dict]]]],
    valid_scope: Callable[[], Awaitable[dict | None]],
    invalidated_read: Callable[[list[str]], Awaitable[set[str]]],
    fetched_k: int,
    wanted: int,
    invalidated: set[str],
    checked: set[str],
) -> list[list[dict]]:
    """Hit lists without superseded documents. One that this leaves short of `wanted`
    is read deeper, and past `_MAX_REFETCH` once more within the valid documents only
    (`valid_scope`). Costs one batched lookup when nothing was superseded. Records
    what it learned in `invalidated` / `checked`."""

    async def check(lists: list[list[dict]]) -> None:
        unseen = {h["doc_id"] for hits in lists for h in hits} - checked
        if unseen:
            invalidated.update(await invalidated_read(sorted(unseen)))
            checked.update(unseen)

    await check(hit_lists)
    if not invalidated:
        return hit_lists

    async def settle(hits: list[dict], read) -> tuple[list[dict], bool]:
        """(valid hits, whether there may be more behind the superseded ones)"""
        k = fetched_k
        while True:
            valid = [h for h in hits if h["doc_id"] not in invalidated]
            if len(valid) >= wanted or len(hits) < k:
                return (valid if k == fetched_k else valid[:wanted]), False
            if k >= wanted * _MAX_REFETCH:
                return valid, True
            k *= 4
            hits = await read(k)
            await check([hits])

    settled = await asyncio.gather(*map(settle, hit_lists, reads))
    lists = [valid for valid, _ in settled]
    buried = [i for i, (_, more) in enumerate(settled) if more]
    scope = await valid_scope() if buried else None
    if scope is not None:
        found = await asyncio.gather(*(reads[i](wanted, scope) for i in buried))
        for i, hits in zip(buried, found, strict=True):
            lists[i] = hits
            checked.update(h["doc_id"] for h in hits)
    return lists


async def _collapse_near_dups(store: "Store", pool: list[dict]) -> list[dict]:
    """Collapse near-duplicate clusters in the candidate pool to one
    representative each (the best-retrieved member), so re-ingested paraphrases
    don't crowd out distinct chunks. Non-destructive — the dropped members still
    exist in the store; they're just not surfaced twice in one result set. The
    surviving representative records its canonical link in `near_dup_of`.

    Contradiction guard: a member whose NUMBERS disagree with the kept
    representative is not collapsed away — ">=0.95 cosine" catches "$100M" vs
    "$0M" texts that are contradictions, not duplicates, and hiding one side of
    a factual disagreement is a memory-correctness bug. Keeping both merely
    costs a pool slot (the reranker orders them)."""
    links = await store.get_near_dup_links([c["id"] for c in pool])
    if not links:
        return pool

    def canonical(cid: str) -> str:
        # follow the link chain to the cluster's canonical id (cycle-guarded)
        seen: set[str] = set()
        while cid in links and cid not in seen:
            seen.add(cid)
            cid = links[cid]
        return cid

    groups: dict[str, list[dict]] = {}
    for cand in pool:
        cand["near_dup_of"] = links.get(cand["id"])
        groups.setdefault(canonical(cand["id"]), []).append(cand)

    out: list[dict] = []
    for members in groups.values():
        members.sort(key=lambda c: c["retrieval_score"], reverse=True)
        kept = [members[0]]
        for m in members[1:]:
            if numeric_conflict(m.get("text") or "", members[0].get("text") or ""):
                kept.append(m)  # numeric contradiction — surface both sides
        out.extend(kept)
    return out


async def _sparse_pool_scores(
    store: "Store",
    http: httpx.AsyncClient,
    query: str,
    pool: list[dict],
    settings: "Settings",
) -> list[float]:
    """Per-candidate learned-sparse score in [0, 1], or all-zeros.

    Embeds the query's BGE-M3 sparse vector and dots it against each candidate's
    stored sparse weights (fetched in one batched store read over the pool). Any
    missing piece — feature off, no sparse endpoint, weights never ingested —
    yields zeros, so the dense pipeline is unaffected (cf. HyDE / reranker
    fallbacks).
    """
    if not settings.sparse_enabled:
        return [0.0] * len(pool)
    query_sparse = await embed_sparse_text(http, query)
    if not query_sparse:
        return [0.0] * len(pool)
    weights = await store.get_sparse_weights([c["id"] for c in pool])
    if not weights:
        return [0.0] * len(pool)
    return sparse_scores(query_sparse, [weights.get(c["id"]) for c in pool])


async def _query_embedding(
    http: httpx.AsyncClient, query: str, settings: "Settings"
) -> list[float]:
    """Embedding of the query; short queries get the HyDE treatment.

    Short/ambiguous queries embed far from the answer-shaped chunks they
    should match. HyDE bridges that asymmetry by blending in the embedding of
    a hypothetical answer. Long queries skip it (HyDE can slightly hurt
    well-formed queries), and any LLM failure falls back to the plain query.
    The fulltext channel always keeps the raw query text.
    """
    # instruction-tuned embedders want a task instruction on the query side
    # (empty by default — a no-op for BGE-M3); the HyDE hypothetical is
    # answer/passage-shaped, so it takes the passage-side instruction instead
    q_instr = settings.query_instruction
    use_hyde = (
        settings.hyde_enabled
        and len(query.split()) <= settings.hyde_max_query_words
    )
    if use_hyde:
        hypothetical = await generate_hypothetical_answer(http, query)
        if hypothetical:
            query_emb, hypo_emb = await embed_texts(
                http, [q_instr + query, settings.passage_instruction + hypothetical]
            )
            w = settings.hyde_query_weight
            blended = w * np.asarray(query_emb) + (1.0 - w) * np.asarray(hypo_emb)
            norm = np.linalg.norm(blended)
            if norm > 0:
                return (blended / norm).tolist()
    return await embed_text(http, q_instr + query)


async def fetch_valid_context(
    store: "Store",
    chunk_id: str,
    before: int,
    after: int,
    include_invalidated: bool | None = None,
) -> list[dict] | None:
    """Neighbouring chunks along the NEXT_CHUNK chain, honoring the same
    default-valid contract as search: context belonging to a document
    superseded via /invalidate is dropped unless `include_invalidated`
    (None = the server default). Context is intra-document, so the filter is
    all-or-nothing on the anchor's document. Returns None when the anchor
    chunk does not exist. Core-layer logic so every interface (HTTP, MCP via
    its proxy, library callers) inherits one implementation.
    """
    rows = await store.fetch_context(chunk_id, before, after)
    if rows is None:
        return None
    show_invalid = (
        get_settings().include_invalidated
        if include_invalidated is None
        else include_invalidated
    )
    invalidated_read = getattr(store, "invalidated_documents", None)
    if rows and not show_invalid and invalidated_read is not None:
        invalid = await invalidated_read(sorted({r["doc_id"] for r in rows}))
        if invalid:
            rows = [r for r in rows if r["doc_id"] not in invalid]
    return rows

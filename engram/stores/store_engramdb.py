"""Engram-DB — a purpose-built, embedded RAG store (prototype).

One process, no server, no GDS. Implements the engram `Store` protocol with only
the parts the evaluation ([docs/engram-db.md](../docs/engram-db.md)) showed pull
their weight, and leaves out the overhead that didn't:

  * dense vector ANN  → usearch index per channel (sub-linear), with optional
                        f16/i8 quantization; b1 (binary) uses a hamming shortlist
                        + exact-cosine rescore. Falls back to an exact matmul when
                        usearch is absent.
  * lexical (BM25)    → an in-memory inverted index over text + summary + context
                        (so **contextual BM25** comes for free)
  * graph             → **native in-memory adjacency**: NEXT_CHUNK (doc → ordered
                        chunk ids) and HAS_KEYWORD (keyword → chunk ids), traversed
                        directly. The eval showed a SQL keyword self-join is the
                        worst-scaling store op; native adjacency is the fix.
  * proximity         → per-hop decay (the pipeline's only built-in; PPR was
                        removed project-wide after it added no measurable
                        quality for ~65 % of the latency at scale).

Supported: multi-tenant isolation, recency, contextual retrieval (+ BM25),
learned-sparse re-scoring, near-duplicate links, implicit feedback. Deliberately
**not** supported (no measured payoff here, all the cost): community
synthesis, structured-entity graph — those stay Neo4j-only.

Persistence: an optional pickle snapshot at `path` (in-memory only when `path` is
None). A prototype: brute-force ANN and whole-snapshot persistence are fine at
small/medium scale; the production tier swaps in an ANN index + an incremental
on-disk segment format.
"""

from __future__ import annotations

import math
import pickle
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .store import STORES
from .store_common import (
    coerce_sparse_weights,
    removal_deleted,
    removal_kept,
    reuse_chunk_record,
    scoped_fetch_k,
    should_delete_document,
    source_removal_outcome,
    tenant_scopes,
)

try:  # optional ANN index for sub-linear vector search (+ quantization)
    from usearch.index import Index as _UIndex

    _USEARCH = True
except Exception:  # pragma: no cover - falls back to exact matmul
    _USEARCH = False

if TYPE_CHECKING:
    from ..config import Settings
    from ..core.channels import VectorChannel

_TOKEN_RE = re.compile(r"\w+")
_BM25_K1 = 1.5
_BM25_B = 0.75
# popcount per byte value, for b1 (binary-quantized) hamming over packed uint8
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
# b1 shortlist oversampling: take k*this by hamming, then exact-cosine rescore.
# 16× recovers full-precision ranking on the tested corpora (see docs/engram-db.md).
_B1_RESCORE_MULT = 16


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class EngramDBStore:
    """Embedded vector + lexical + native-graph store (the engram Store protocol)."""

    def __init__(
        self,
        path: str | None = None,
        quantization: str = "f32",
        tenant_overfetch: int = 8,
    ) -> None:
        self._path = Path(path) if path else None
        self._quant = quantization or "f32"  # f32 | f16 | i8 | b1 (usearch dtype)
        # ANN over-fetch multiple for tenant-filtered queries (see tenant_fetch_k)
        self._tenant_overfetch = tenant_overfetch
        # documents: id -> {title, sources, created_at}
        self._docs: dict[str, dict[str, Any]] = {}
        # chunks: id -> full chunk record (text/summary/keywords/embeddings/...)
        self._chunks: dict[str, dict[str, Any]] = {}
        # NEXT_CHUNK adjacency: doc_id -> [chunk_id in seq order]
        self._doc_chunks: dict[str, list[str]] = {}
        # HAS_KEYWORD adjacency: lowercased keyword -> set(chunk_id)
        self._keyword_index: dict[str, set[str]] = {}
        # lexical inverted index: token -> {chunk_id: term-frequency}
        self._postings: dict[str, dict[str, int]] = {}
        self._doc_len: dict[str, int] = {}  # chunk_id -> token count
        # implicit-relevance feedback: list of (query, query_id, [chunk_id])
        self._feedback: list[dict[str, Any]] = []
        # per-channel vector matrices for a single-matmul ANN-free search, rebuilt
        # lazily when chunks change: {prop: {"ids", "mat" (N×dim, L2-normalized),
        # "tenants" (object array)}}. Not persisted — recomputed on load.
        self._vec_cache: dict[str, dict[str, Any]] = {}
        self._vec_dirty = True

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def connect(self) -> None:
        if self._path and self._path.exists():
            with open(self._path, "rb") as f:
                state = pickle.load(f)
            self.__dict__.update(state)
            self._path = Path(self._path)  # restore after dict update
            self._vec_cache = {}
            self._vec_dirty = True

    async def init_schema(self) -> None:
        # nothing to build: the in-memory indexes are maintained on write
        return None

    async def verify_connectivity(self) -> None:
        return None  # always reachable (in-process)

    async def close(self) -> None:
        if self._path:
            # _vec_cache is recomputable; don't bloat the snapshot with it
            skip = {"_path", "_vec_cache"}
            state = {k: v for k, v in self.__dict__.items() if k not in skip}
            self._path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._path, "wb") as f:
                pickle.dump(state, f)

    # ── index maintenance ────────────────────────────────────────────────────
    def _index_chunk(self, rec: dict[str, Any]) -> None:
        cid = rec["id"]
        # lexical: text + summary + context (contextual BM25)
        blob = " ".join(
            x for x in (rec.get("text"), rec.get("summary"), rec.get("context")) if x
        )
        tokens = _tokenize(blob)
        self._doc_len[cid] = len(tokens)
        tf: dict[str, int] = {}
        for t in tokens:
            tf[t] = tf.get(t, 0) + 1
        for t, c in tf.items():
            self._postings.setdefault(t, {})[cid] = c
        # keyword adjacency
        for kw in {k.lower() for k in rec.get("keywords") or []}:
            self._keyword_index.setdefault(kw, set()).add(cid)

    def _deindex_chunk(self, cid: str) -> None:
        rec = self._chunks.get(cid)
        if rec is None:
            return
        blob = " ".join(
            x for x in (rec.get("text"), rec.get("summary"), rec.get("context")) if x
        )
        for t in set(_tokenize(blob)):
            posting = self._postings.get(t)
            if posting:
                posting.pop(cid, None)
                if not posting:
                    self._postings.pop(t, None)
        for kw in {k.lower() for k in rec.get("keywords") or []}:
            s = self._keyword_index.get(kw)
            if s:
                s.discard(cid)
                if not s:
                    self._keyword_index.pop(kw, None)
        self._doc_len.pop(cid, None)

    def _drop_document(self, doc_id: str) -> int:
        n = 0
        for cid in self._doc_chunks.pop(doc_id, []):
            self._deindex_chunk(cid)
            self._chunks.pop(cid, None)
            n += 1
        self._docs.pop(doc_id, None)
        if n:
            self._vec_dirty = True
        return n

    def _rebuild_vectors(self) -> None:
        """(Re)build the per-channel vector index used for search.

        One entry per embedding property: parallel id + tenant arrays plus either a
        usearch ANN **index** (sub-linear search; the production path) or, when
        usearch is absent, an L2-normalized (N × dim) **matrix** for an exact
        matmul. Rebuilt lazily when chunks change."""
        by_prop: dict[str, list[tuple[str, Any, Any, str]]] = {}
        for rec in self._chunks.values():
            for prop, vec in rec["embeddings"].items():
                by_prop.setdefault(prop, []).append(
                    (rec["id"], vec, rec.get("tenant_id"), rec["doc_id"])
                )
        cache: dict[str, dict[str, Any]] = {}
        for prop, rows in by_prop.items():
            mat = np.asarray([v for _, v, _, _ in rows], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            mat = mat / norms
            entry: dict[str, Any] = {
                "ids": [cid for cid, _, _, _ in rows],
                "tenants": np.asarray([t for _, _, t, _ in rows], dtype=object),
                # parallel doc ids for the document-level `doc_ids` scope filter
                "docs": np.asarray([d for _, _, _, d in rows], dtype=object),
            }
            if self._quant == "b1":
                # binary quantization (1 bit/dim → the cache holds vectors 32×
                # smaller than f32): a packed-bit **hamming shortlist** then an
                # **exact-cosine rescore** of that shortlist (2-stage), so the final
                # ranking is full-precision — the binary stage only has to keep the
                # right docs in a generous shortlist, not order them. The rescore
                # reads the f32 vectors from the chunk store (no duplicate matrix
                # in the cache). The full 32× *RAM* win additionally needs those
                # chunk embeddings out of core (the on-disk/mmap segment format);
                # in this in-memory prototype they stay resident for MMR/dedup.
                # usearch's own quantizers don't do this rescore, so b1 is a
                # self-contained code path.
                entry["codes"] = np.packbits(mat > 0, axis=1)
            elif _USEARCH:
                # dtype quantizes the stored vectors (f16/i8) for memory; the
                # query stays f32 and usearch de-quantizes for scoring
                idx = _UIndex(ndim=mat.shape[1], metric="cos", dtype=self._quant)
                idx.add(np.arange(len(rows), dtype=np.int64), mat)
                entry["index"] = idx
            else:
                entry["mat"] = mat
            cache[prop] = entry
        self._vec_cache = cache
        self._vec_dirty = False

    def _cosine_topk(
        self, prop: str, embedding: list[float], k: int,
        tenant_id: str | list[str] | None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosine) for one channel — ANN index when available,
        exact matmul otherwise. Scope filtering (tenant scopes and/or a
        document-id set) over-fetches the index then keeps the caller's k (same
        trick as the per-tenant ef_search bump elsewhere)."""
        if self._vec_dirty:
            self._rebuild_vectors()
        entry = self._vec_cache.get(prop)
        if not entry or not entry["ids"] or k <= 0:
            return []
        scopes = tenant_scopes(tenant_id)
        allowed = list(doc_ids) if doc_ids is not None else None
        allowed_set = set(allowed) if allowed is not None else None
        ids, tenants, docs = entry["ids"], entry["tenants"], entry["docs"]
        q = np.asarray(embedding, dtype=np.float32)
        q = q / (float(np.linalg.norm(q)) or 1.0)
        n = len(ids)

        if "codes" in entry:  # b1: hamming shortlist → exact-cosine rescore
            codes = entry["codes"]
            qbits = np.packbits(q > 0)
            ham = _POPCOUNT[np.bitwise_xor(codes, qbits)].sum(axis=1, dtype=np.int32)
            if scopes is not None:
                ham[~np.isin(tenants, scopes)] = np.iinfo(np.int32).max  # drop
            if allowed is not None:
                ham[~np.isin(docs, allowed)] = np.iinfo(np.int32).max  # drop
            shortlist = min(n, k * _B1_RESCORE_MULT)
            cand = (
                np.argpartition(ham, shortlist - 1)[:shortlist]
                if shortlist < n
                else np.arange(n)
            )
            # rescore the shortlist with exact cosine, reading the f32 vectors from
            # the chunk store (the cache keeps only the bits, not a second matrix)
            cmat = np.asarray(
                [self._chunks[ids[int(i)]]["embeddings"][prop] for i in cand],
                dtype=np.float32,
            )
            cnorm = np.linalg.norm(cmat, axis=1, keepdims=True)
            cnorm[cnorm == 0] = 1.0
            cscore = (cmat / cnorm) @ q  # exact cosine on the shortlist (rescore)
            out = []
            for si in np.argsort(-cscore):
                i = int(cand[si])
                if scopes is not None and tenants[i] not in scopes:
                    continue
                if allowed_set is not None and docs[i] not in allowed_set:
                    continue
                out.append((ids[i], float(cscore[si])))
                if len(out) >= k:
                    break
            return out

        if "index" in entry:
            # honor TENANT_OVERFETCH like the other backends (was a hardcoded k*8);
            # a doc_ids filter over-fetches the same way (post-index predicate)
            scoped = scopes is not None or allowed is not None
            count = scoped_fetch_k(k, scoped, self._tenant_overfetch, cap=n)
            m = entry["index"].search(q, count)
            out = []
            for key, dist in zip(np.atleast_1d(m.keys), np.atleast_1d(m.distances), strict=False):
                i = int(key)
                if scopes is not None and tenants[i] not in scopes:
                    continue
                if allowed_set is not None and docs[i] not in allowed_set:
                    continue
                out.append((ids[i], 1.0 - float(dist)))  # cos: sim = 1 - distance
                if len(out) >= k:
                    break
            return out

        scores = entry["mat"] @ q  # exact cosine (rows already normalized)
        if scopes is not None:
            scores = np.where(np.isin(tenants, scopes), scores, -np.inf)
        if allowed is not None:
            scores = np.where(np.isin(docs, allowed), scores, -np.inf)
        kk = min(k, n)
        idx = np.argpartition(-scores, kk - 1)[:kk] if kk < n else np.arange(n)
        idx = idx[np.argsort(-scores[idx])]
        return [(ids[i], float(scores[i])) for i in idx if scores[i] != -np.inf]

    # ── documents ────────────────────────────────────────────────────────────
    async def save_document(
        self, doc_id: str, title: str, sources: list[str], chunks: list[dict[str, Any]]
    ) -> None:
        # replace any previous version (keeps re-ingest idempotent)
        existing = self._docs.get(doc_id)
        created_at = existing["created_at"] if existing else time.time()
        self._drop_document(doc_id)
        self._docs[doc_id] = {
            "title": title, "sources": list(sources), "created_at": created_at,
        }
        ordered: list[str] = []
        for ch in chunks:
            rec = {
                "id": ch["id"],
                "doc_id": doc_id,
                "seq": ch["seq"],
                "text": ch.get("text"),
                "summary": ch.get("summary") or "",
                "keywords": list(ch.get("keywords") or []),
                "sparse_weights": ch.get("sparse_weights"),
                "near_dup_of": ch.get("near_dup_of"),
                "tenant_id": ch.get("tenant_id"),
                "context": ch.get("context") or "",
                "embeddings": {
                    p: np.asarray(v, dtype=np.float32)
                    for p, v in ch["embeddings"].items()
                },
            }
            self._chunks[rec["id"]] = rec
            self._index_chunk(rec)
            ordered.append(rec["id"])
        ordered.sort(key=lambda c: self._chunks[c]["seq"])
        self._doc_chunks[doc_id] = ordered
        self._vec_dirty = True

    async def delete_document(self, doc_id: str) -> int | None:
        if doc_id not in self._docs:
            return None
        return self._drop_document(doc_id)

    async def get_document(self, doc_id: str) -> dict[str, Any] | None:
        doc = self._docs.get(doc_id)
        if doc is None:
            return None
        cids = self._doc_chunks.get(doc_id, [])
        keywords = sorted(
            {k.lower() for c in cids for k in self._chunks[c].get("keywords") or []}
        )
        return {
            "sources": list(doc["sources"]),
            "chunk_count": len(cids),
            "keywords": keywords,
        }

    async def add_document_source(self, doc_id: str, source: str) -> None:
        doc = self._docs.get(doc_id)
        if doc and source not in doc["sources"]:
            doc["sources"].append(source)

    async def invalidate_document(self, doc_id: str) -> bool:
        # bi-temporal stage 1: non-destructive supersession marker; a full
        # re-ingest (delete + save) creates a fresh doc entry and so reinstates
        doc = self._docs.get(doc_id)
        if doc is None:
            return False
        doc["invalidated_at"] = time.time()  # snapshot-persisted on close()
        return True

    async def invalidated_documents(self, doc_ids: list[str]) -> set[str]:
        return {
            d for d in doc_ids if self._docs.get(d, {}).get("invalidated_at")
        }

    async def remove_document_source(
        self, doc_id: str, source: str
    ) -> dict[str, Any] | None:
        doc = self._docs.get(doc_id)
        if doc is None:
            return None
        # shared reference-counting rule (fixes two drifts vs neo4j/pgvector:
        # removing a never-present source no longer tears down an already-
        # unreferenced document, and the keep-case reports deleted_chunks=0)
        remaining, was_present = source_removal_outcome(doc["sources"], source)
        if not should_delete_document(remaining, was_present):
            doc["sources"] = remaining
            return removal_kept(remaining)
        deleted_chunks = self._drop_document(doc_id)
        return removal_deleted(deleted_chunks)

    async def list_documents(self) -> list[dict[str, Any]]:
        out = []
        for doc_id, doc in self._docs.items():
            out.append({
                "id": doc_id,
                "title": doc["title"],
                "sources": list(doc["sources"]),
                "created_at": None,
                "chunk_count": len(self._doc_chunks.get(doc_id, [])),
            })
        out.sort(key=lambda d: self._docs[d["id"]]["created_at"], reverse=True)
        return out

    async def fetch_document_chunks(
        self, doc_id: str, embedding_props: list[str]
    ) -> list[dict[str, Any]]:
        out = []
        for cid in self._doc_chunks.get(doc_id, []):
            rec = self._chunks[cid]
            out.append(reuse_chunk_record(
                text=rec["text"],
                summary=rec["summary"],
                keywords=list(rec["keywords"]),
                context=rec.get("context", ""),
                embedding_props=embedding_props,
                embeddings={
                    p: v.tolist() for p, v in rec["embeddings"].items()
                },
                sparse_weights=rec.get("sparse_weights"),
            ))
        return out

    # ── retrieval ────────────────────────────────────────────────────────────
    def _tenant_ok(
        self, rec: dict[str, Any], tenant_id: str | list[str] | None
    ) -> bool:
        scopes = tenant_scopes(tenant_id)
        return scopes is None or rec.get("tenant_id") in scopes

    @staticmethod
    def _doc_ok(rec: dict[str, Any], allowed: set[str] | None) -> bool:
        """Document-level scope filter (the resolved `doc_ids` form of a
        `sources` read) — None = no filter."""
        return allowed is None or rec.get("doc_id") in allowed

    async def source_document_ids(self, sources: list[str]) -> list[str]:
        requested = set(sources)
        return [
            doc_id
            for doc_id, doc in self._docs.items()
            if requested.intersection(doc.get("sources") or [])
        ]

    def _hit(self, rec: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "id": rec["id"], "doc_id": rec["doc_id"], "text": rec["text"],
            "summary": rec["summary"], "keywords": list(rec["keywords"]),
            "content_embedding": rec["embeddings"]["content_embedding"].tolist(),
            "tenant_id": rec.get("tenant_id"), "score": score,
        }

    async def vector_search(
        self, channel: VectorChannel, embedding: list[float], k: int,
        tenant_id: str | list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        return [
            self._hit(self._chunks[cid], score)
            for cid, score in self._cosine_topk(
                channel.embedding_prop, embedding, k, tenant_id, doc_ids
            )
        ]

    def _bm25(self, query: str, tenant_id: str | None) -> dict[str, float]:
        terms = _tokenize(query)
        if not terms or not self._doc_len:
            return {}
        n = len(self._doc_len)
        avgdl = sum(self._doc_len.values()) / n
        scores: dict[str, float] = {}
        for t in set(terms):
            posting = self._postings.get(t)
            if not posting:
                continue
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for cid, tf in posting.items():
                dl = self._doc_len.get(cid, 0)
                denom = tf + _BM25_K1 * (1 - _BM25_B + _BM25_B * dl / avgdl)
                scores[cid] = scores.get(cid, 0.0) + idf * (tf * (_BM25_K1 + 1)) / denom
        return scores

    async def fulltext_search(
        self, query: str, k: int, tenant_id: str | list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        scores = self._bm25(query, tenant_id)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        allowed = set(doc_ids) if doc_ids is not None else None
        out = []
        for cid, s in ranked:
            rec = self._chunks.get(cid)
            if rec is None or not self._tenant_ok(rec, tenant_id):
                continue
            if not self._doc_ok(rec, allowed):
                continue
            out.append(self._hit(rec, s))
            if len(out) >= k:
                break
        return out

    async def fetch_siblings(
        self, seed_ids: list[str], keyword_sibling_limit: int, sequence_max_hops: int
    ) -> list[dict[str, Any]]:
        hops = max(1, int(sequence_max_hops))
        seeds = set(seed_ids)
        out: list[dict[str, Any]] = []
        for sid in seed_ids:
            seed = self._chunks.get(sid)
            if seed is None:
                continue
            # NEXT_CHUNK: same document, within ±hops of the seed's seq position
            ordered = self._doc_chunks.get(seed["doc_id"], [])
            try:
                pos = ordered.index(sid)
            except ValueError:
                pos = None
            if pos is not None:
                for off in range(-hops, hops + 1):
                    j = pos + off
                    if off == 0 or j < 0 or j >= len(ordered):
                        continue
                    cid = ordered[j]
                    if cid in seeds:
                        continue
                    sib = self._chunks[cid]
                    out.append(self._sib(seed, sib, "sequence",
                                         "after" if off > 0 else "before",
                                         abs(off), 1.0))
            # HAS_KEYWORD: chunks sharing a keyword, top-N by shared count
            shared: dict[str, int] = {}
            for kw in {k.lower() for k in seed.get("keywords") or []}:
                for cid in self._keyword_index.get(kw, ()):
                    if cid != sid and cid not in seeds:
                        shared[cid] = shared.get(cid, 0) + 1
            for cid, count in sorted(
                shared.items(), key=lambda x: x[1], reverse=True
            )[:keyword_sibling_limit]:
                out.append(self._sib(seed, self._chunks[cid], "keyword",
                                     "lateral", 1, float(count)))
        return out

    def _sib(self, seed, sib, via, direction, distance, strength) -> dict[str, Any]:
        return {
            "seed_id": seed["id"], "id": sib["id"], "doc_id": sib["doc_id"],
            "text": sib["text"], "summary": sib["summary"],
            "keywords": list(sib["keywords"]),
            "content_embedding": sib["embeddings"]["content_embedding"].tolist(),
            "tenant_id": sib.get("tenant_id"), "via": via, "direction": direction,
            "distance": distance, "strength": strength,
        }

    async def fetch_context(
        self, chunk_id: str, before: int, after: int
    ) -> list[dict[str, Any]] | None:
        anchor = self._chunks.get(chunk_id)
        if anchor is None:
            return None
        ordered = self._doc_chunks.get(anchor["doc_id"], [])
        try:
            pos = ordered.index(chunk_id)
        except ValueError:
            return None
        lo, hi = max(0, pos - int(before)), min(len(ordered), pos + int(after) + 1)
        out = []
        for j in range(lo, hi):
            rec = self._chunks[ordered[j]]
            out.append({
                "id": rec["id"], "doc_id": rec["doc_id"], "seq": rec["seq"],
                "text": rec["text"], "summary": rec["summary"],
                "keywords": list(rec["keywords"]), "offset": rec["seq"] - anchor["seq"],
            })
        return out

    async def get_sparse_weights(
        self, chunk_ids: list[str]
    ) -> dict[str, dict[str, float]]:
        out = {}
        for cid in chunk_ids:
            rec = self._chunks.get(cid)
            sparse = coerce_sparse_weights(rec.get("sparse_weights")) if rec else None
            if sparse:
                out[cid] = sparse
        return out

    async def nearest_chunks(
        self, embedding: list[float], k: int, min_sim: float,
        exclude_doc_id: str | None = None,
        tenant_id: str | list[str] | None = None,
    ) -> list[dict[str, Any]]:
        # full ranked list via the matmul, then apply min_sim + exclude_doc_id
        # (this is the ingest-time dedup primitive, not the search hot path)
        ranked = self._cosine_topk(
            "content_embedding", embedding, len(self._chunks), tenant_id
        )
        out = []
        for cid, sim in ranked:
            if sim < min_sim:
                break
            rec = self._chunks[cid]
            if exclude_doc_id and rec["doc_id"] == exclude_doc_id:
                continue
            out.append({"id": rec["id"], "doc_id": rec["doc_id"],
                        "seq": rec["seq"], "text": rec["text"], "sim": sim})
            if len(out) >= k:
                break
        return out

    async def get_near_dup_links(self, chunk_ids: list[str]) -> dict[str, str]:
        out = {}
        for cid in chunk_ids:
            rec = self._chunks.get(cid)
            if rec and rec.get("near_dup_of"):
                out[cid] = rec["near_dup_of"]
        return out

    async def get_chunk_recency(self, chunk_ids: list[str]) -> dict[str, float]:
        now = time.time()
        out = {}
        for cid in chunk_ids:
            rec = self._chunks.get(cid)
            if rec is None:
                continue
            doc = self._docs.get(rec["doc_id"])
            if doc:
                out[cid] = max(0.0, now - doc["created_at"])
        return out

    async def record_feedback(
        self,
        query: str,
        used_chunk_ids: list[str],
        query_id: str | None = None,
        query_embedding: list[float] | None = None,
    ) -> int:
        valid = [c for c in used_chunk_ids if c in self._chunks]
        if valid:
            rec: dict[str, Any] = {
                "query": query, "query_id": query_id, "chunk_ids": valid
            }
            if query_embedding is not None:
                v = np.asarray(query_embedding, dtype=np.float32)
                rec["q_emb"] = v / (float(np.linalg.norm(v)) or 1.0)  # store normalized
            self._feedback.append(rec)
        return len(valid)

    async def memory_candidates(
        self,
        query_embedding: list[float],
        min_sim: float,
        max_neighbors: int,
        tenant_id: str | list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Agent-memory recall: chunk hits that were *used* for past queries similar
        to this one, each scored by the best query-query cosine (`memory_score`).
        The learning side of the write-path — retrieval that improves from real
        usage, which a stateless pipeline cannot do. Only considers feedback
        recorded with an embedding."""
        fb = [f for f in self._feedback if "q_emb" in f]
        if not fb:
            return []
        allowed = set(doc_ids) if doc_ids is not None else None
        q = np.asarray(query_embedding, dtype=np.float32)
        q = q / (float(np.linalg.norm(q)) or 1.0)
        sims = np.stack([f["q_emb"] for f in fb]) @ q  # cosine (rows normalized)
        scored: dict[str, float] = {}
        for i in np.argsort(-sims)[: max(0, int(max_neighbors))]:
            s = float(sims[i])
            if s < min_sim:
                break
            for cid in fb[int(i)]["chunk_ids"]:
                rec = self._chunks.get(cid)
                if rec is None or not self._tenant_ok(rec, tenant_id):
                    continue
                if not self._doc_ok(rec, allowed):
                    continue
                if s > scored.get(cid, 0.0):
                    scored[cid] = s
        return [
            {**self._hit(self._chunks[cid], s), "memory_score": s}
            for cid, s in scored.items()
        ]

    # ── optional capabilities: deliberately unsupported ──────────────────────
    async def detect_communities(self, min_size: int) -> list[dict[str, Any]] | None:
        return None

    async def save_communities(self, communities: list[dict[str, Any]]) -> int:
        raise NotImplementedError("community synthesis is neo4j-only")

    async def list_communities(self) -> list[dict[str, Any]]:
        return []

    async def community_vectors(self) -> list[dict[str, Any]]:
        return []

    async def upsert_entities(self, label: str, items: list[dict[str, Any]]) -> int:
        raise NotImplementedError("structured-entity ingest is neo4j-only")

    async def upsert_relations(
        self, from_label: str, rel_type: str, to_label: str,
        items: list[dict[str, Any]],
    ) -> int:
        raise NotImplementedError("structured-entity ingest is neo4j-only")


@STORES.register("engramdb")
def _make_engramdb_store(settings: Settings) -> EngramDBStore:
    return EngramDBStore(
        getattr(settings, "engramdb_path", "") or None,
        getattr(settings, "engramdb_quantization", "f32") or "f32",
        tenant_overfetch=getattr(settings, "tenant_overfetch", 8),
    )

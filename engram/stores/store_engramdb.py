"""Engram-DB — a purpose-built, embedded RAG store.

One process, no server, no GDS. Implements the engram `Store` protocol with only
the parts the evaluation ([docs/engram-db.md](../docs/engram-db.md)) showed pull
their weight, and leaves out the overhead that didn't:

  * dense vectors     → exact cosine up to `ann_threshold` chunks (faster than a
                        graph at that size, and perfect recall), beyond it a
                        usearch ANN graph per channel (f32/f16/i8) built off the
                        event loop, or b1: a hamming shortlist + exact rescore.
                        A scoped read (tenant / document set) scans its scope
                        exactly whenever the graph would come back short.
  * lexical (BM25)    → an in-memory inverted index over text + summary + context
                        (so **contextual BM25** comes for free)
  * graph             → **native in-memory adjacency**: NEXT_CHUNK (doc → ordered
                        chunk ids) and HAS_KEYWORD (keyword → chunks), traversed
                        directly. The eval showed a SQL keyword self-join is the
                        worst-scaling store op; native adjacency is the fix.
  * proximity         → per-hop decay (the pipeline's only built-in; PPR was
                        removed project-wide after it added no measurable
                        quality for ~65 % of the latency at scale).

Supported: multi-tenant isolation, recency, contextual retrieval (+ BM25),
learned-sparse re-scoring, near-duplicate links, implicit feedback, supersession
with point-in-time reads. Deliberately **not** supported (no measured payoff
here, all the cost): community synthesis, structured-entity graph — those stay
Neo4j-only.

Persistence: with a `path`, every write is journaled before it is applied and the
state is folded into an atomic snapshot at start and shutdown (see
engramdb_journal.py). Without one the store is in-memory only. Everything derived
(indexes, adjacency) is rebuilt on load and never written.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from ..core.schema import (
    SCHEMA_MISMATCH_MSG,
    schema_guard_decision,
    schema_signature,
    wider_signatures,
)
from .engramdb_index import (
    LexicalIndex,
    PostingIndex,
    VectorColumn,
    one_blas_thread,
    top_scored,
)
from .engramdb_journal import Persistence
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

if TYPE_CHECKING:
    from ..config import Settings
    from ..core.channels import VectorChannel

log = logging.getLogger(__name__)

# b1 shortlist oversampling: take k*this by hamming, then exact-cosine rescore. On
# 53k real BGE-M3 vectors recall@12 is 0.955 with 16 and 0.990 with 64, for 0.3 ms.
_B1_RESCORE_MULT = 64
# fold the journal into a new snapshot while running once it outgrows both this
# and twice the snapshot (it is always folded at start and shutdown)
_COMPACT_MIN_BYTES = 256 * 1024 * 1024


def _now() -> float:
    """Epoch seconds at the microsecond precision of an ISO timestamp, so that a
    `created_at` read from the API and passed back as `as_of` names this instant."""
    return round(time.time(), 6)


def _lexical_text(rec: dict[str, Any]) -> str:
    """What BM25 sees of a chunk: text + summary + context (contextual BM25)."""
    return " ".join(x for x in (rec.get("text"), rec.get("summary"), rec.get("context")) if x)


def _keywords(rec: dict[str, Any]) -> dict[str, int]:
    return {k.lower(): 1 for k in rec.get("keywords") or []}


class EngramDBStore:
    """Embedded vector + lexical + native-graph store (the engram Store protocol)."""

    # save_document swaps a document's old version for the new one in one step, so
    # ingest must not delete it first (that would open a window where it is lost)
    replaces_on_save = True

    def __init__(
        self,
        path: str | None = None,
        quantization: str = "f32",
        tenant_overfetch: int = 8,
        ann_threshold: int = 20_000,
        fsync: bool = True,
    ) -> None:
        self._files = Persistence(path, fsync) if path else None
        self._quant = quantization or "f32"  # f32 | f16 | i8 | b1
        # ANN over-fetch multiple for scope-filtered queries (see scoped_fetch_k)
        self._tenant_overfetch = tenant_overfetch
        self._ann_threshold = ann_threshold
        self._ann_builds: set[asyncio.Task] = set()
        self._write_lock = asyncio.Lock()
        self._writes: set[asyncio.Task] = set()  # keeps the running ones alive
        self._compact_above = 0  # journal size that triggers the next fold
        self._reset()

    def _reset(self) -> None:
        # ── persisted state ──
        # documents: id -> {title, sources, created_at, [invalidated_at,
        # superseded_by, supersede_key]}
        self._docs: dict[str, dict[str, Any]] = {}
        # chunks: id -> full chunk record (text/summary/keywords/embeddings/...)
        self._chunks: dict[str, dict[str, Any]] = {}
        # NEXT_CHUNK adjacency: doc_id -> [chunk_id in seq order]
        self._doc_chunks: dict[str, list[str]] = {}
        # implicit-relevance feedback: list of (query, query_id, [chunk_id])
        self._feedback: list[dict[str, Any]] = []
        self._signature: str | None = None
        # ── derived indexes, by slot ──
        self._slot: dict[str, int] = {}  # chunk id -> slot
        self._slot_chunk: list[str | None] = []  # slot -> chunk id
        self._free: list[int] = []
        self._columns: dict[str, VectorColumn] = {}  # embedding prop -> vectors
        self._lexical = LexicalIndex()
        self._keyword_index = PostingIndex()  # HAS_KEYWORD adjacency
        self._tenant_slots: dict[str | None, set[int]] = {}
        self._key_docs: dict[str, set[str]] = {}  # supersede_key -> document ids

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def connect(self) -> None:
        if self._files is None:
            return
        state, journal = self._files.load()
        try:
            self._reset()
            if state:
                self._feedback = list(state.get("_feedback") or [])
                self._signature = state.get("signature")
                for doc_id, cids in (state.get("_doc_chunks") or {}).items():
                    recs = [state["_chunks"][cid] for cid in cids]
                    self._put_document(doc_id, state["_docs"][doc_id], recs)
            for op in journal:
                self._apply(op)
            if journal:
                self._fold()
        except BaseException:
            self._files.release()
            raise

    async def init_schema(self) -> None:
        """Nothing to build (the indexes are maintained on write) — but refuse to
        mix embeddings: the stored vectors must match the configured model."""
        from ..config import get_settings

        settings = get_settings()
        current = schema_signature(settings)
        if self._chunks and schema_guard_decision(
            self._signature, current, settings.schema_guard_mode,
            wider_signatures(settings),
        ):
            log.warning(SCHEMA_MISMATCH_MSG)
        if self._signature != current:
            await self._write(lambda: (("signature", current), None))

    async def verify_connectivity(self) -> None:
        return None  # always reachable (in-process)

    async def close(self) -> None:
        for column in self._columns.values():
            column.ann_off = True  # a graph half built is not worth waiting for
        if self._ann_builds:
            await asyncio.gather(*self._ann_builds, return_exceptions=True)
        if self._files is None or self._files._lock is None:
            return
        async with self._write_lock:  # after the writes still under way
            try:
                if self._files.journal_bytes or not self._files.path.exists():
                    self._fold()
            finally:
                self._files.release()

    def _state(self) -> dict[str, Any]:
        return {
            "format": 2,
            "signature": self._signature,
            "_docs": self._docs,
            "_chunks": self._chunks,
            "_doc_chunks": self._doc_chunks,
            "_feedback": self._feedback,
        }

    # ── writes: journal first, then memory ───────────────────────────────────
    async def _write(self, change: Callable[[], tuple[tuple | None, Any]]) -> Any:
        """Make one write. `change` reads the current state and returns (journal
        entry or None for nothing to do, result); its result is returned.

        The disk is waited for in a thread, so searches go on meanwhile (an fsync
        on a busy disk can take seconds). Writes run one after another, each from
        reading the state to applying the change, and to the end even if the caller
        is cancelled: a half-written journal entry would damage the next one."""
        if self._files is None:
            op, result = change()
            if op is not None:
                self._apply(op)
            return result

        async def run() -> Any:
            async with self._write_lock:
                op, result = change()
                if op is not None:
                    await asyncio.to_thread(self._files.append, op)
                    self._apply(op)
                    limit = max(
                        _COMPACT_MIN_BYTES,
                        2 * self._files.snapshot_bytes,
                        self._compact_above,
                    )
                    if self._files.journal_bytes > limit:
                        await asyncio.to_thread(self._fold)
                return result

        task = asyncio.get_running_loop().create_task(run())
        self._writes.add(task)
        task.add_done_callback(self._writes.discard)
        return await asyncio.shield(task)

    def _fold(self) -> None:
        """Fold the journal into a new snapshot. Failing (a full disk) loses
        nothing, since every write is in the journal: report it and go on, but try
        again only once the journal has grown by half."""
        try:
            self._files.write_snapshot(self._state())
            self._compact_above = 0
        except OSError:
            log.exception("engramdb: could not write a snapshot; the journal is kept")
            self._compact_above = int(1.5 * self._files.journal_bytes)

    def _apply(self, op: tuple) -> None:
        """Apply one write (live, or replayed from the journal)."""
        kind, *args = op
        if kind == "save":
            self._put_document(*args)
        elif kind == "drop":
            self._drop_document(*args)
        elif kind == "docs":  # replaced metadata of existing documents
            for doc_id, doc in args[0].items():
                self._unkey(doc_id)
                self._docs[doc_id] = doc
                self._key(doc_id)
        elif kind == "feedback":
            self._feedback.append(args[0])
        elif kind == "signature":
            self._signature = args[0]
        else:
            raise ValueError(f"unknown engramdb journal entry {kind!r}")

    def _key(self, doc_id: str) -> None:
        key = self._docs[doc_id].get("supersede_key")
        if key:
            self._key_docs.setdefault(key, set()).add(doc_id)

    def _unkey(self, doc_id: str) -> None:
        key = self._docs.get(doc_id, {}).get("supersede_key")
        if key and key in self._key_docs:
            self._key_docs[key].discard(doc_id)
            if not self._key_docs[key]:
                del self._key_docs[key]

    def _put_document(
        self, doc_id: str, doc: dict[str, Any], recs: list[dict[str, Any]]
    ) -> None:
        self._drop_document(doc_id)
        self._docs[doc_id] = doc
        self._key(doc_id)
        for rec in recs:
            self._put_chunk(rec)
        self._doc_chunks[doc_id] = [
            r["id"] for r in sorted(recs, key=lambda r: r["seq"])
        ]

    def _put_chunk(self, rec: dict[str, Any]) -> None:
        cid = rec["id"]
        if self._free:
            slot = self._free.pop()
            self._slot_chunk[slot] = cid
        else:
            slot = len(self._slot_chunk)
            self._slot_chunk.append(cid)
        self._slot[cid] = slot
        self._chunks[cid] = rec
        for prop, vec in rec["embeddings"].items():
            column = self._columns.get(prop)
            if column is None:
                column = self._columns[prop] = VectorColumn(len(vec), self._quant)
            # the record keeps a view of the column's row: one copy in memory
            rec["embeddings"][prop] = column.put(slot, vec)
        self._lexical.add(slot, _lexical_text(rec))
        self._keyword_index.add(slot, _keywords(rec))
        self._tenant_slots.setdefault(rec.get("tenant_id"), set()).add(slot)

    def _drop_document(self, doc_id: str) -> int:
        cids = self._doc_chunks.pop(doc_id, [])
        for cid in cids:
            rec = self._chunks.pop(cid)
            slot = self._slot.pop(cid)
            self._slot_chunk[slot] = None
            for prop in rec["embeddings"]:
                self._columns[prop].drop(slot)
            self._lexical.remove(slot, _lexical_text(rec))
            self._keyword_index.remove(slot, _keywords(rec))
            tenant = self._tenant_slots[rec.get("tenant_id")]
            tenant.discard(slot)
            if not tenant:
                del self._tenant_slots[rec.get("tenant_id")]
            self._free.append(slot)
        self._unkey(doc_id)
        self._docs.pop(doc_id, None)
        if not self._chunks:
            self._columns = {}  # an emptied store accepts a new embedding dimension
        return len(cids)

    # ── vector search ────────────────────────────────────────────────────────
    def _scope_slots(
        self, tenant_id: str | list[str] | None, doc_ids: list[str] | None
    ) -> np.ndarray | None:
        """The slots a scoped read may surface; None = unscoped."""
        scopes = tenant_scopes(tenant_id)
        if scopes is None and doc_ids is None:
            return None
        if doc_ids is None:
            slots = {s for t in scopes for s in self._tenant_slots.get(t, ())}
        else:
            slots = {
                self._slot[cid]
                for doc_id in doc_ids
                for cid in self._doc_chunks.get(doc_id, ())
                if scopes is None or self._chunks[cid].get("tenant_id") in scopes
            }
        out = np.fromiter(slots, dtype=np.int64, count=len(slots))
        out.sort()
        return out

    def _cosine_topk(
        self, prop: str, embedding: list[float], k: int,
        tenant_id: str | list[str] | None,
        doc_ids: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        """Top-k (chunk_id, cosine) for one channel, best first.

        Exact whenever the rows to consider — the scope, or the whole corpus — are
        at most `ann_threshold`. Above that the ANN graph answers (over-fetched in
        proportion to how selective the scope is), and a scoped read it leaves
        short of k is redone exactly: filtering a global top-N would otherwise
        silently lose a small scope inside a large corpus."""
        column = self._columns.get(prop)
        if column is None or not column.count or k <= 0:
            return []
        q = np.asarray(embedding, dtype=np.float32)
        if q.shape != (column.dim,):
            raise ValueError(
                f"query embedding has {q.size} dimensions, the stored vectors have "
                f"{column.dim} — was the embedding model changed without re-ingesting?"
            )
        q = q / (float(np.linalg.norm(q)) or 1.0)
        scope = self._scope_slots(tenant_id, doc_ids)
        size = column.count if scope is None else len(scope)
        if column.ann_wants_build(self._ann_threshold):
            self._schedule_ann(column)

        if size <= self._ann_threshold:
            hits = column.exact(q, k, column.live_slots() if scope is None else scope)
        elif self._quant == "b1":
            hits = column.hamming(
                q, k, column.live_slots() if scope is None else scope, _B1_RESCORE_MULT
            )
        elif column.ann_ready():
            fetch = scoped_fetch_k(k, scope is not None, self._tenant_overfetch)
            if scope is not None:
                fetch = max(fetch, math.ceil(1.5 * k * column.count / size))
            hits = column.approximate(q, k, fetch, scope)
            if scope is not None and len(hits) < min(k, size):
                hits = column.exact(q, k, scope)
        else:  # the graph is still being built (or usearch is not installed)
            hits = column.exact(q, k, column.live_slots() if scope is None else scope)
        return [(self._slot_chunk[slot], score) for slot, score in hits]

    def _schedule_ann(self, column: VectorColumn) -> None:
        async def build() -> None:
            try:
                await column.build_ann()
            except Exception:
                column.ann_off = True  # or every search would start another one
                log.exception("engramdb: ANN build failed; searches stay exact")

        column._touched = set()  # claims the build before the task first runs
        task = asyncio.get_running_loop().create_task(build())
        self._ann_builds.add(task)
        task.add_done_callback(self._ann_builds.discard)

    # ── documents ────────────────────────────────────────────────────────────
    async def save_document(
        self, doc_id: str, title: str, sources: list[str], chunks: list[dict[str, Any]]
    ) -> None:
        """Store a document, replacing any previous version in one step. A save is
        a new assertion: it is dated now and clears any invalidation."""
        recs = [
            {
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
                    p: np.array(v, dtype=np.float32) for p, v in ch["embeddings"].items()
                },
            }
            for ch in chunks
        ]

        def change():
            self._check_dimensions(doc_id, recs)
            doc = {"title": title, "sources": list(sources), "created_at": _now()}
            return ("save", doc_id, doc, recs), None

        await self._write(change)

    def _check_dimensions(self, doc_id: str, recs: list[dict[str, Any]]) -> None:
        """Reject vectors that do not fit the stored ones before anything is
        written — unless this document is all there is to replace."""
        replaces_all = len(self._doc_chunks.get(doc_id, ())) == len(self._chunks)
        dims = {} if replaces_all else {p: c.dim for p, c in self._columns.items()}
        for rec in recs:
            for prop, vec in rec["embeddings"].items():
                want = dims.setdefault(prop, len(vec))
                if vec.shape != (want,):
                    raise ValueError(
                        f"{prop} has {vec.size} dimensions, the store holds {want} — "
                        "was the embedding model changed without re-ingesting?"
                    )

    async def delete_document(self, doc_id: str) -> int | None:
        def change():
            if doc_id not in self._docs:
                return None, None
            return ("drop", doc_id), len(self._doc_chunks.get(doc_id, []))

        return await self._write(change)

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
            "tenant_id": self._chunks[cids[0]].get("tenant_id") if cids else None,
            "supersede_key": doc.get("supersede_key"),
        }

    async def add_document_source(self, doc_id: str, source: str) -> None:
        def change():
            doc = self._docs.get(doc_id)
            if doc is None or source in doc["sources"]:
                return None, None
            return self._changed(doc_id, sources=[*doc["sources"], source]), None

        await self._write(change)

    def _changed(self, doc_id: str, **changes: Any) -> tuple:
        """Journal entry for new metadata of one document."""
        return ("docs", {doc_id: {**self._docs[doc_id], **changes}})

    async def invalidate_document(self, doc_id: str) -> bool:
        # bi-temporal stage 1: non-destructive supersession marker; a full
        # re-ingest creates a fresh doc entry and so reinstates
        def change():
            if doc_id not in self._docs:
                return None, False
            if self._docs[doc_id].get("invalidated_at"):  # the first end counts
                return None, True
            return self._changed(doc_id, invalidated_at=_now()), True

        return await self._write(change)

    async def invalidated_documents(self, doc_ids: list[str]) -> set[str]:
        return {
            d for d in doc_ids if self._docs.get(d, {}).get("invalidated_at")
        }

    async def documents_with_key(self, key: str) -> list[str]:
        return self._valid_with_key(key)

    def _valid_with_key(self, key: str) -> list[str]:
        return sorted(
            d for d in self._key_docs.get(key, ()) if not self._docs[d].get("invalidated_at")
        )

    async def supersede_documents(self, doc_id: str, key: str) -> list[str]:
        def change():
            doc = self._docs.get(doc_id)
            if doc is None:
                return None, []
            old = [d for d in self._valid_with_key(key) if d != doc_id]
            # closing the old interval exactly where the new one opens leaves no
            # instant at which both, or neither, were valid. (An older document
            # given the key later takes over now, not back when it was first stored.)
            now = _now()
            changes = {
                d: {
                    **self._docs[d],
                    "invalidated_at": doc["created_at"]
                    if doc["created_at"] >= self._docs[d]["created_at"]
                    else now,
                    "superseded_by": doc_id,
                }
                for d in old
            }
            return ("docs", {**changes, doc_id: {**doc, "supersede_key": key}}), old

        return await self._write(change)

    async def documents_valid_at(self, timestamp: float) -> list[str]:
        return [
            doc_id
            for doc_id, doc in self._docs.items()
            if doc["created_at"] <= timestamp
            and (not doc.get("invalidated_at") or doc["invalidated_at"] > timestamp)
        ]

    async def remove_document_source(
        self, doc_id: str, source: str
    ) -> dict[str, Any] | None:
        def change():
            doc = self._docs.get(doc_id)
            if doc is None:
                return None, None
            # shared reference-counting rule (see store_common)
            remaining, was_present = source_removal_outcome(doc["sources"], source)
            if should_delete_document(remaining, was_present):
                chunk_count = len(self._doc_chunks.get(doc_id, []))
                return ("drop", doc_id), removal_deleted(chunk_count)
            op = self._changed(doc_id, sources=remaining) if was_present else None
            return op, removal_kept(remaining)

        return await self._write(change)

    async def list_documents(self) -> list[dict[str, Any]]:
        def iso(ts: float | None) -> str | None:
            return datetime.fromtimestamp(ts, UTC).isoformat() if ts else None

        return [
            {
                "id": doc_id,
                "title": doc["title"],
                "sources": list(doc["sources"]),
                "created_at": iso(doc["created_at"]),
                "chunk_count": len(self._doc_chunks.get(doc_id, [])),
                "invalidated_at": iso(doc.get("invalidated_at")),
                "superseded_by": doc.get("superseded_by"),
            }
            for doc_id, doc in sorted(
                self._docs.items(), key=lambda x: x[1]["created_at"], reverse=True
            )
        ]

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
            # a copy, not the row view: the slot may be rewritten by a concurrent
            # ingest while this search awaits the reranker
            "content_embedding": rec["embeddings"]["content_embedding"].copy(),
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

    async def fulltext_search(
        self, query: str, k: int, tenant_id: str | list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        hits = self._lexical.search(query, k, self._scope_slots(tenant_id, doc_ids))
        return [self._hit(self._chunks[self._slot_chunk[slot]], s) for slot, s in hits]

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
            for slot, count in self._keyword_neighbours(seed, seeds, keyword_sibling_limit):
                sib = self._chunks[self._slot_chunk[slot]]
                out.append(self._sib(seed, sib, "keyword", "lateral", 1, count))
        return out

    def _keyword_neighbours(
        self, seed: dict[str, Any], exclude: set[str], limit: int
    ) -> list[tuple[int, float]]:
        """(slot, shared keyword count), strongest first."""
        found = [self._keyword_index.arrays(kw) for kw in _keywords(seed)]
        slots = [f[0] for f in found if f is not None]
        if not slots:
            return []
        shared = np.bincount(np.concatenate(slots), minlength=len(self._slot_chunk))
        shared[[self._slot[cid] for cid in exclude if cid in self._slot]] = 0
        near = np.flatnonzero(shared)
        return top_scored(near, shared[near].astype(np.float64), limit)

    def _sib(self, seed, sib, via, direction, distance, strength) -> dict[str, Any]:
        return {
            "seed_id": seed["id"], "id": sib["id"], "doc_id": sib["doc_id"],
            "text": sib["text"], "summary": sib["summary"],
            "keywords": list(sib["keywords"]),
            "content_embedding": sib["embeddings"]["content_embedding"].copy(),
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
        # the excluded document's own chunks may fill the top, so look past them
        own = len(self._doc_chunks.get(exclude_doc_id, ())) if exclude_doc_id else 0
        out = []
        for cid, sim in self._cosine_topk(
            "content_embedding", embedding, k + own, tenant_id
        ):
            if sim < min_sim or len(out) >= k:
                break
            rec = self._chunks[cid]
            if exclude_doc_id and rec["doc_id"] == exclude_doc_id:
                continue
            out.append({"id": rec["id"], "doc_id": rec["doc_id"],
                        "seq": rec["seq"], "text": rec["text"], "sim": sim})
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
        def change():
            valid = [c for c in used_chunk_ids if c in self._chunks]
            if not valid:
                return None, 0
            rec: dict[str, Any] = {
                "query": query, "query_id": query_id, "chunk_ids": valid
            }
            if query_embedding is not None:
                v = np.asarray(query_embedding, dtype=np.float32)
                rec["q_emb"] = v / (float(np.linalg.norm(v)) or 1.0)  # store normalized
            return ("feedback", rec), len(valid)

        return await self._write(change)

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
        with one_blas_thread():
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
        settings.engramdb_path or None,
        settings.engramdb_quantization or "f32",
        tenant_overfetch=settings.tenant_overfetch,
        ann_threshold=settings.engramdb_ann_threshold,
        fsync=settings.engramdb_fsync,
    )

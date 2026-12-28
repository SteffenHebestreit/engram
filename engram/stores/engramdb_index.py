"""In-process index structures behind the engramdb store.

Everything is addressed by an integer **slot** (one per chunk, reused after a
delete), so scoring is numpy over slot arrays instead of Python over id dicts:

  * VectorColumn — one embedding property: raw f32 rows in fixed-size blocks,
                   exact cosine over all rows or any slot subset, plus an
                   optional ANN index (usearch) or 1-bit codes for large corpora.
  * PostingIndex — token -> {slot: count}, with array views cached per token.
  * LexicalIndex — BM25 on top of a PostingIndex.

Why exact first: a full cosine scan of 20k x 1024 takes ~2 ms, while building an
HNSW graph costs ~0.6 ms per vector. Below `ann_threshold` rows the exact scan is
therefore both faster overall and has perfect recall; the graph only pays off
above it, where it is built off the event loop while the exact scan keeps serving.
"""

from __future__ import annotations

import asyncio
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable

import numpy as np
from threadpoolctl import ThreadpoolController

try:  # optional ANN index for sub-linear vector search (+ quantization)
    from usearch.index import Index as _UIndex

    HAS_USEARCH = True
except Exception:  # pragma: no cover - falls back to the exact scan
    HAS_USEARCH = False

_TOKEN_RE = re.compile(r"\w+")
BM25_K1 = 1.5
BM25_B = 0.75
_BLOCK = 1024  # rows per block; blocks never move, so row views stay valid
# candidates the graph search keeps: on real BGE-M3 vectors recall@12 is 0.94 with
# usearch's default of 64 and 0.99 with 256, for 0.7 ms more
_ANN_EXPANSION = 256
# graph hits rescored with the full-precision rows, whatever was asked for. Within
# the expansion they cost nothing extra, and they undo what i8 rounding reorders
_ANN_RESCORE = 128
# popcount per byte value, for b1 without numpy 2's bitwise_count
_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

Scored = list[tuple[int, float]]

_blas = ThreadpoolController()


def one_blas_thread():
    """Context for matrix products during a scan. OpenBLAS starts a thread per core
    for each of them, and for blocks this small the hand-over costs far more than
    the arithmetic: in a 24-core Linux container a scan of 16k rows took 200 ms with
    the default and takes 3 ms with one thread."""
    return _blas.limit(limits=1, user_api="blas")


def tokenize(text: str) -> list[str]:
    """Word tokens, Unicode-normalized so that spelling variants of one word
    match: composed vs decomposed umlauts (PDF/macOS text is often decomposed)
    and case pairs `lower()` misses ("STRASSE" / "Straße")."""
    text = text or ""
    if not text.isascii():
        text = unicodedata.normalize("NFKC", text).casefold()
    else:
        text = text.lower()
    return _TOKEN_RE.findall(text)


def top_scored(slots: np.ndarray, scores: np.ndarray, k: int) -> Scored:
    """The k best (slot, score), best first; ties break on the lower slot so the
    order never depends on hash seeds or partition internals. -inf = excluded."""
    keep = scores > -np.inf
    if not keep.all():
        slots, scores = slots[keep], scores[keep]
    if k <= 0 or not len(scores):
        return []
    if k < len(scores):
        kth = np.partition(scores, len(scores) - k)[len(scores) - k]
        near = scores >= kth  # keep every tie at the cut, then order exactly
        slots, scores = slots[near], scores[near]
    order = np.lexsort((slots, -scores))[:k]
    return [(int(slots[i]), float(scores[i])) for i in order]


def _sign_bits(v: np.ndarray) -> np.ndarray:
    """b1 code of a vector: one bit per dimension, in 64-bit words."""
    bits = np.zeros((len(v) + 63) // 64 * 64, dtype=bool)
    bits[: len(v)] = v > 0
    return np.packbits(bits).view(np.uint64)


def _hamming(codes: np.ndarray, slots: np.ndarray, code: np.ndarray) -> np.ndarray:
    """Differing bits between `code` and each slot's code; in steps that stay in
    the CPU cache (one pass over a large corpus spends its time on page faults)."""
    out = np.empty(len(slots), dtype=np.int32)
    for i in range(0, len(slots), 4 * _BLOCK):
        diff = codes[slots[i : i + 4 * _BLOCK]] ^ code
        if hasattr(np, "bitwise_count"):
            ones = np.bitwise_count(diff)
        else:
            ones = _POPCOUNT[diff.view(np.uint8)]
        out[i : i + 4 * _BLOCK] = ones.sum(axis=1, dtype=np.int32)
    return out


def _grown(arr: np.ndarray, size: int, fill) -> np.ndarray:
    """`arr` with room for at least `size` rows (doubling)."""
    if size <= len(arr):
        return arr
    out = np.full((max(size, 2 * len(arr), _BLOCK), *arr.shape[1:]), fill, dtype=arr.dtype)
    out[: len(arr)] = arr
    return out


class VectorColumn:
    """All vectors of one embedding property, by slot."""

    def __init__(self, dim: int, quantization: str) -> None:
        self.dim = dim
        self.quantization = quantization
        self._blocks: list[np.ndarray] = []
        self._inv_norm = np.zeros(0, dtype=np.float32)
        self._live = np.zeros(0, dtype=bool)
        self.count = 0
        # b1: packed sign bits per slot, maintained on write
        self._codes = np.zeros((0, (dim + 63) // 64), dtype=np.uint64)
        # usearch graph: immutable between builds. `_covered` marks the slots whose
        # current vector is in it; everything else live is the exact-scanned tail,
        # and a graph hit on an uncovered slot is stale and dropped.
        self._ann = None
        self._covered = np.zeros(0, dtype=bool)
        self._ann_size = 0
        self._ann_drift = 0  # _drift() when the graph was published
        self._touched: set[int] | None = None  # slots written while a build runs
        self.ann_off = False  # set to stop a build, or after one failed

    # ── writes ───────────────────────────────────────────────────────────────
    def put(self, slot: int, vector: np.ndarray) -> np.ndarray:
        """Store a vector; returns the view of its row."""
        while slot >= len(self._blocks) * _BLOCK:
            self._blocks.append(np.zeros((_BLOCK, self.dim), dtype=np.float32))
        self._inv_norm = _grown(self._inv_norm, slot + 1, 0.0)
        self._live = _grown(self._live, slot + 1, False)
        self._covered = _grown(self._covered, slot + 1, False)
        row = self._blocks[slot // _BLOCK][slot % _BLOCK]
        row[:] = vector
        norm = float(np.linalg.norm(row))
        self._inv_norm[slot] = 1.0 / norm if norm > 0 else 0.0
        if self.quantization == "b1":
            self._codes = _grown(self._codes, slot + 1, 0)
            self._codes[slot] = _sign_bits(row)
        if not self._live[slot]:
            self._live[slot] = True
            self.count += 1
        self._stale(slot)
        return row

    def drop(self, slot: int) -> None:
        if slot < len(self._live) and self._live[slot]:
            self._live[slot] = False
            self.count -= 1
            self._stale(slot)

    def _stale(self, slot: int) -> None:
        self._covered[slot] = False
        if self._touched is not None:
            self._touched.add(slot)

    # ── exact scan ───────────────────────────────────────────────────────────
    def live_slots(self) -> np.ndarray:
        return np.flatnonzero(self._live)

    def _cosines(self, q: np.ndarray, slots: np.ndarray) -> np.ndarray:
        """Exact cosine of the unit query to each of the ascending `slots`; -inf
        where this column has no vector."""
        out = np.full(len(slots), -np.inf, dtype=np.float32)
        end = min(len(self._live), len(self._blocks) * _BLOCK)
        slots = slots[: np.searchsorted(slots, end)]
        if not len(slots):
            return out
        cuts = np.searchsorted(slots, np.arange(len(self._blocks) + 1) * _BLOCK)
        with one_blas_thread():
            for b in np.flatnonzero(np.diff(cuts)):
                here = slice(cuts[b], cuts[b + 1])
                rows = slots[here] - b * _BLOCK
                block = self._blocks[b]
                if len(rows) == _BLOCK:
                    out[here] = block @ q
                elif len(rows) > _BLOCK // 2:  # cheaper to scan whole than to gather
                    out[here] = (block @ q)[rows]
                else:
                    out[here] = block[rows] @ q
        known = out[: len(slots)]
        known *= self._inv_norm[slots]
        known[~self._live[slots]] = -np.inf
        return out

    def exact(self, q: np.ndarray, k: int, slots: np.ndarray) -> Scored:
        return top_scored(slots, self._cosines(q, slots), k)

    # ── large-corpus paths ───────────────────────────────────────────────────
    def hamming(self, q: np.ndarray, k: int, slots: np.ndarray, oversample: int) -> Scored:
        """b1: hamming shortlist of k*oversample, then exact-cosine rescore, so
        the final ranking is full precision and the bits only have to keep the
        right rows in a generous shortlist."""
        slots = slots[slots < len(self._live)]
        slots = slots[self._live[slots]]
        want = k * oversample
        if want < len(slots):
            ham = _hamming(self._codes, slots, _sign_bits(q))
            slots = np.sort(slots[np.argpartition(ham, want - 1)[:want]])
        return self.exact(q, k, slots)

    def _tail(self) -> np.ndarray:
        n = len(self._live)
        return np.flatnonzero(self._live & ~self._covered[:n])

    def ann_ready(self) -> bool:
        return self._ann is not None

    def ann_wants_build(self, threshold: int) -> bool:
        """Whether a (re)build is due: none yet, or the exact-scanned tail plus
        the graph's dead entries outgrew what a scan absorbs cheaply."""
        if not HAS_USEARCH or self.quantization == "b1" or self.ann_off:
            return False
        if self._touched is not None:  # one is running
            return False
        if self.count <= threshold:
            return False
        if self._ann is None:
            return True
        return self._drift() - self._ann_drift > max(threshold, self.count // 5)

    def _drift(self) -> int:
        """Rows only the exact tail serves + graph entries that are dead."""
        covered = int(np.count_nonzero(self._covered))
        return (self.count - covered) + (self._ann_size - covered)

    async def build_ann(self) -> None:
        """Build a fresh graph in a worker thread and publish it. Rows written
        meanwhile are tracked and stay in the exact tail, so a torn read of one
        can never surface."""
        slots = self.live_slots()
        self._touched = set()
        try:
            built = await asyncio.to_thread(self._build, slots)
            if built is None:
                return
            index, reachable = built
            covered = np.zeros(len(self._live), dtype=bool)
            covered[slots[reachable]] = True
            if self._touched:
                covered[list(self._touched)] = False
            self._ann, self._covered, self._ann_size = index, covered, len(slots)
            self._ann_drift = self._drift()
        finally:
            self._touched = None

    def _build(self, slots: np.ndarray):
        """(graph, which of `slots` can be found in it), or None when stopped.

        usearch inserts in parallel, and vectors inserted at the same moment can end
        up without a link leading to them: 0.8 % of a real corpus, which no search
        effort would ever return (inserting serially avoids it but takes 10x as
        long). So every vector is looked up once; the lost ones stay in the tail."""
        index = _UIndex(ndim=self.dim, metric="cos", dtype=self.quantization)
        parts = [slots[i : i + 4 * _BLOCK] for i in range(0, len(slots), 4 * _BLOCK)]
        for part in parts:
            if self.ann_off:
                return None
            index.add(part.astype(np.uint64), self._rows(part))
        reachable = []
        for part in parts:
            if self.ann_off:
                return None
            rows = self._rows(part)
            # (one row in: usearch answers without the row dimension)
            keys = index.search(rows, min(8, len(slots))).keys.reshape(len(part), -1)
            found = (keys == part[:, None].astype(np.uint64)).any(axis=1)
            # among more identical vectors than were asked for, any stands for all
            for i in np.flatnonzero(~found):
                found[i] = np.array_equal(self._rows(keys[i, -1:])[0], rows[i])
            reachable.append(found)
        index.expansion_search = _ANN_EXPANSION
        return index, np.concatenate(reachable)

    def _rows(self, slots: np.ndarray) -> np.ndarray:
        return np.stack([self._blocks[s // _BLOCK][s % _BLOCK] for s in slots])

    def approximate(self, q: np.ndarray, k: int, fetch: int, scope: np.ndarray | None) -> Scored:
        """Graph hits (restricted to the `scope` slots) and the tail, scored
        exactly. May come back short of k under a selective scope — the caller then
        falls back to the exact scan."""
        # look past dead entries: a few at first, all of them only if they crowd
        # the top (a document rewritten many times leaves its old versions there)
        fetch = max(fetch, _ANN_RESCORE)
        dead = self._ann_size - int(np.count_nonzero(self._covered))
        most = min(self._ann_size, fetch + dead)
        ask = min(most, fetch + 8 + fetch // 4)
        while True:
            m = self._ann.search(q, ask)
            keys = np.atleast_1d(m.keys).astype(np.int64)
            ok = self._covered[keys]
            if ask >= most or np.count_nonzero(ok) >= fetch:
                break
            ask = min(most, 4 * ask)
        tail = self._tail()
        if scope is not None:
            mask = np.zeros(len(self._live), dtype=bool)
            mask[scope[scope < len(mask)]] = True
            ok &= mask[keys]
            tail = tail[mask[tail]]
        keys = keys[ok]
        if len(keys):
            with one_blas_thread():
                sims = (self._rows(keys) @ q) * self._inv_norm[keys]
        else:
            sims = np.zeros(0, dtype=np.float32)
        return top_scored(
            np.concatenate([keys, tail]), np.concatenate([sims, self._cosines(q, tail)]), k
        )


class PostingIndex:
    """token -> {slot: count}. Reads go through per-token arrays that are cached
    until the token changes, so repeated queries stay in numpy."""

    def __init__(self) -> None:
        self._postings: dict[str, dict[int, int]] = {}
        self._arrays: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def add(self, slot: int, counts: dict[str, int]) -> None:
        for token, n in counts.items():
            self._postings.setdefault(token, {})[slot] = n
            self._arrays.pop(token, None)

    def remove(self, slot: int, tokens: Iterable[str]) -> None:
        for token in tokens:
            posting = self._postings.get(token)
            if posting is None:
                continue
            posting.pop(slot, None)
            self._arrays.pop(token, None)
            if not posting:
                del self._postings[token]

    def arrays(self, token: str) -> tuple[np.ndarray, np.ndarray] | None:
        """(slots, counts) for a token, or None when no chunk has it."""
        cached = self._arrays.get(token)
        if cached is None:
            posting = self._postings.get(token)
            if not posting:
                return None
            n = len(posting)
            cached = self._arrays[token] = (
                np.fromiter(posting.keys(), dtype=np.int64, count=n),
                np.fromiter(posting.values(), dtype=np.float64, count=n),
            )
        return cached


class LexicalIndex:
    """BM25 (Lucene idf) over slots."""

    def __init__(self) -> None:
        self._index = PostingIndex()
        self._length = np.zeros(0, dtype=np.float64)
        self._total = 0
        self._count = 0

    def add(self, slot: int, text: str) -> None:
        counts = Counter(tokenize(text))
        self._index.add(slot, counts)
        self._length = _grown(self._length, slot + 1, 0.0)
        self._length[slot] = n = sum(counts.values())
        self._total += n
        self._count += 1

    def remove(self, slot: int, text: str) -> None:
        self._index.remove(slot, set(tokenize(text)))
        self._total -= int(self._length[slot])
        self._length[slot] = 0.0
        self._count -= 1

    def search(self, query: str, k: int, scope: np.ndarray | None) -> Scored:
        """Top-k (slot, score) with a positive score, optionally within a set of
        slots."""
        if not self._count or not self._total:
            return []
        scores = np.zeros(len(self._length), dtype=np.float64)
        avg = self._total / self._count
        for token in sorted(set(tokenize(query))):
            found = self._index.arrays(token)
            if found is None:
                continue
            slots, tf = found
            idf = math.log(1 + (self._count - len(slots) + 0.5) / (len(slots) + 0.5))
            norm = BM25_K1 * (1 - BM25_B + BM25_B * self._length[slots] / avg)
            scores[slots] += idf * tf * (BM25_K1 + 1) / (tf + norm)
        if scope is not None:
            inside = np.zeros(len(scores), dtype=bool)
            inside[scope] = True
            scores[~inside] = 0.0
        hits = np.flatnonzero(scores > 0)
        return top_scored(hits, scores[hits], k)

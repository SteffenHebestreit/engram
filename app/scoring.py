import re

import numpy as np

# optional sign + a digit run that may contain internal separators/dots
# (captures "-15", "100", "1,000", "2.4.1", "3.14")
_NUM_RE = re.compile(r"[-+]?\d[\d.,]*")


def _num_fingerprint(text: str) -> list[str]:
    """Sorted multiset of normalized numeric TOKENS — the comparable numeric
    fingerprint of a chunk. Tokens are compared as canonical strings, not parsed
    floats, so multi-dot tokens (versions/IPs/dates like "2.4.1") and signed
    values ("-15") are preserved instead of silently dropped — those were the
    dangerous false-negatives (a real contradiction collapsing). Plain decimals
    are canonicalized (1.0 == 1 == 1.00) to avoid formatting-only false positives.
    """
    out = []
    for tok in _NUM_RE.findall(text):
        t = tok.rstrip(".,").replace(",", "")  # drop trailing punct + thousands seps
        try:
            f = float(t)  # only single-dot/plain numbers parse; canonicalize them
            out.append(str(int(f)) if f == int(f) else repr(f))
        except ValueError:
            out.append(t)  # multi-dot / version-like: compare literally
    return sorted(out)


def numeric_conflict(a: str, b: str) -> bool:
    """Whether two near-identical texts disagree numerically.

    The near-dup contradiction hazard: "revenue was $100M" and "revenue was $0M"
    sit ~0.95 cosine apart, so the dedup write-path links them — but they are
    contradictions, not duplicates, and collapsing them hides one side of a
    factual disagreement. Two texts conflict when their numeric fingerprints
    differ (including one having numbers the other lacks). No numbers on either
    side = no conflict detectable here. Deliberately no-LLM and conservative in
    the safe direction: a false positive keeps one extra candidate in the pool;
    a false negative hides a fact. (Known residual false-negative: magnitude
    suffixes — "$100M" vs "$100B" share the token "100"; the reranker still
    orders both, but the guard can't distinguish them.)
    """
    fa, fb = _num_fingerprint(a), _num_fingerprint(b)
    if not fa and not fb:
        return False
    return fa != fb


def dbsf_normalize(scores: list[float]) -> list[float]:
    """Distribution-based score fusion normalization.

    Z-score each value against the channel's own score distribution, clip to
    +/- 3 sigma, and map to [0, 1]. Unlike min-max this is robust to a single
    outlier hit compressing the rest of the channel into a meaningless band.
    """
    if not scores:
        return []
    arr = np.asarray(scores, dtype=np.float64)
    std = arr.std()
    if std == 0:
        return [0.5] * len(scores)
    z = np.clip((arr - arr.mean()) / std, -3.0, 3.0)
    return ((z + 3.0) / 6.0).tolist()


def mmr_select(
    relevance: list[float],
    embeddings: list[list[float]],
    k: int,
    lambda_: float,
) -> list[int]:
    """Maximal Marginal Relevance: greedily pick k indices balancing relevance
    against redundancy with what is already selected.

    mmr_i = lambda * rel_i - (1 - lambda) * max_j(cos(emb_i, emb_j selected))

    Relevance is min-max normalized internally so lambda trades off against
    cosine similarity on a comparable scale. Returns selected indices in pick
    order (best first).
    """
    n = len(relevance)
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return sorted(range(n), key=lambda i: relevance[i], reverse=True)

    rel = np.asarray(relevance, dtype=np.float64)
    spread = rel.max() - rel.min()
    rel = (rel - rel.min()) / spread if spread > 0 else np.full(n, 0.5)

    emb = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(emb, axis=1)
    norms[norms == 0] = 1.0
    emb = emb / norms[:, None]

    selected = [int(np.argmax(rel))]
    # running max cosine similarity of each candidate to the selected set
    max_sim = emb @ emb[selected[0]]
    while len(selected) < k:
        mmr = lambda_ * rel - (1.0 - lambda_) * max_sim
        mmr[selected] = -np.inf
        pick = int(np.argmax(mmr))
        selected.append(pick)
        max_sim = np.maximum(max_sim, emb @ emb[pick])
    return selected


def autocut(scores: list[float], min_keep: int, min_gap: float) -> int:
    """How many of the descending-sorted scores to keep.

    Min-max normalizes the scores (scale-agnostic, reranker output may be
    logits or probabilities) and cuts before the first drop of at least
    `min_gap` between consecutive results, never keeping fewer than
    `min_keep`. Returns len(scores) when no such cliff exists.
    """
    n = len(scores)
    if n <= min_keep:
        return n
    arr = np.asarray(scores, dtype=np.float64)
    spread = arr.max() - arr.min()
    if spread == 0:
        return n
    arr = (arr - arr.min()) / spread
    for i in range(max(min_keep, 1), n):
        if arr[i - 1] - arr[i] >= min_gap:
            return i
    return n


def retrieval_confidence(
    rerank_scores: list[float],
) -> tuple[float | None, float | None]:
    """Raw retrieval-confidence signal for an agent to threshold (CRAG-style).

    Returns `(top_rerank_score, score_gap)`:
    - `top_rerank_score`: the best hit's reranker score (absolute relevance —
      scale depends on the reranker, so compare within one deployment; note it is
      the fused score when the reranker is disabled/unavailable, a different scale).
    - `score_gap`: the min-max normalized margin between the best two hits over the
      result set in [0, 1] — ~1.0 = a clear winner, ~0 = the top hits are
      indistinguishable (ambiguous retrieval). **None with fewer than THREE
      results**: the min-max needs a third point to define the range, otherwise the
      gap is trivially 1.0 for any two results regardless of their real closeness.

    Deliberately RAW (not a {high/ambiguous/low} label): an authoritative wrong
    label is worse than a number the agent thresholds for its own re-query loop.
    """
    if not rerank_scores:
        return None, None
    ordered = sorted(rerank_scores, reverse=True)
    top = ordered[0]
    # need >=3 points: with 2, spread == the gap itself, so the normalized gap is
    # always 1.0 ("clear winner") even for 0.501 vs 0.500 — a misleading signal.
    if len(ordered) < 3:
        return top, None
    spread = ordered[0] - ordered[-1]
    gap = (ordered[0] - ordered[1]) / spread if spread > 0 else 0.0
    return top, gap


def sparse_dot(a: dict[str, float], b: dict[str, float]) -> float:
    """Dot product of two BGE-M3 learned-sparse term-weight maps (over shared
    terms) — the exact-term match score the dense vector smooths away."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):  # iterate the smaller map
        a, b = b, a
    return sum(weight * b.get(term, 0.0) for term, weight in a.items())


def sparse_scores(
    query_sparse: dict[str, float] | None,
    candidate_sparse: list[dict[str, float] | None],
) -> list[float]:
    """Score each candidate's sparse map against the query's, normalized to
    [0, 1] (by the max) so it combines with the other fused-score components."""
    if not query_sparse:
        return [0.0] * len(candidate_sparse)
    raw = [sparse_dot(query_sparse, cand or {}) for cand in candidate_sparse]
    top = max(raw, default=0.0)
    if top <= 0:
        return [0.0] * len(raw)
    return [value / top for value in raw]


def recency_decay(age_seconds: float, half_life_seconds: float) -> float:
    """Exponential recency in (0, 1]: 1.0 for a brand-new chunk, 0.5 at one
    half-life, decaying toward 0 for old content. A non-positive half-life (or
    age) disables decay (returns 1.0)."""
    if half_life_seconds <= 0 or age_seconds <= 0:
        return 1.0
    return float(0.5 ** (age_seconds / half_life_seconds))


def recency_blend(
    rerank_scores: list[float], recency_scores: list[float], weight: float
) -> list[float]:
    """Blend reranker relevance with recency for the final ordering.

    Reranker output may be logits or probabilities, so its absolute scale is not
    comparable to recency's [0, 1]; the relevance is therefore min-max normalized
    within the result set, then blended as
    ``(1 - weight) * norm_relevance + weight * recency``. `weight` = 0 reproduces
    pure-relevance ordering; 1 sorts purely by recency. Applied *after* reranking
    so recency is an orthogonal final signal the reranker cannot overwrite."""
    n = len(rerank_scores)
    if n == 0:
        return []
    arr = np.asarray(rerank_scores, dtype=np.float64)
    spread = arr.max() - arr.min()
    norm = (arr - arr.min()) / spread if spread > 0 else np.full(n, 0.5)
    rec = np.asarray(recency_scores, dtype=np.float64)
    return ((1.0 - weight) * norm + weight * rec).tolist()


def median_proximity_scores(embeddings: list[list[float]]) -> list[float]:
    """Score each embedding by cosine similarity to the element-wise median
    vector of the whole result set, mapped to [0, 1].

    Results that sit close to the "center of mass" of what the search found
    score high; outliers far from the median score low.
    """
    if not embeddings:
        return []
    if len(embeddings) == 1:
        return [1.0]

    arr = np.asarray(embeddings, dtype=np.float64)
    median_vec = np.median(arr, axis=0)

    median_norm = np.linalg.norm(median_vec)
    if median_norm == 0:
        return [0.5] * len(embeddings)

    row_norms = np.linalg.norm(arr, axis=1)
    row_norms[row_norms == 0] = 1.0
    cosine = (arr @ median_vec) / (row_norms * median_norm)

    # cosine in [-1, 1] -> [0, 1]
    return ((cosine + 1.0) / 2.0).tolist()

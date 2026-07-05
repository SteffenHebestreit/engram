"""B6 probe -- does query expansion (multi-query / RAG-Fusion, no-LLM) beat plain
dense+rerank UNDER the reranker? Measure-first: if it doesn't help here, don't add
it to engram's pipeline (the reranker-ceiling prior says upstream recall tweaks wash
out unless they surface genuinely NEW relevant docs the reranker can then promote).

Method (NO LLM, so it runs in the controlled bench):
  * PRF (Rocchio, embedding space): expand the query vector toward the centroid of
    its top-`prf_k` initial dense hits, re-retrieve -> a second ranking.
  * RRF-fuse the original + PRF rankings -> the multi-query candidate set.
  * Rerank the fused top-`depth` and score nDCG@10; compare to reranking the plain
    dense top-`depth` (= the dense+rerank baseline), with a paired sign test.
Also reports Recall@100 (fused vs plain) -- if PRF doesn't even add recall, it can't
help post-rerank.

    RR=BAAI/bge-reranker-v2-m3 MQ_DATASETS=scifact,nfcorpus python -m bench.multi_query_probe
"""

from __future__ import annotations

import os


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal-rank fusion of several rankings (each a list of item ids, best
    first). RRF score = sum over rankings of 1/(k + rank). Returns items sorted by
    fused score. `k` damps the contribution of low ranks (RAG-Fusion default 60)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


def rocchio(qv, prf_vecs, alpha: float = 1.0, beta: float = 0.5):
    """Embedding-space pseudo-relevance feedback: move the query vector toward the
    centroid of the top pseudo-relevant docs (Rocchio, no negatives), renormalized.
    `prf_vecs` is a (m, d) array of the top-m initial-hit vectors. NO LLM."""
    import numpy as np

    qv = np.asarray(qv, dtype=np.float32)
    prf_vecs = np.asarray(prf_vecs, dtype=np.float32)
    if prf_vecs.size == 0:
        return qv
    expanded = alpha * qv + beta * prf_vecs.mean(axis=0)
    norm = np.linalg.norm(expanded)
    return expanded / norm if norm > 0 else qv


def main() -> None:
    import numpy as np
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from bench.compare import (
        ensure_dataset,
        load_jsonl,
        load_qrels,
        ndcg_at_k,
        paired_delta,
    )

    embed_model = os.environ.get("MQ_EMBED", "BAAI/bge-m3")
    rr = os.environ.get("RR", "BAAI/bge-reranker-v2-m3")
    datasets = os.environ.get("MQ_DATASETS", "scifact,nfcorpus").split(",")
    depth = int(os.environ.get("MQ_DEPTH", "50"))
    prf_k = int(os.environ.get("MQ_PRF_K", "10"))
    alpha = float(os.environ.get("MQ_ALPHA", "1.0"))
    beta = float(os.environ.get("MQ_BETA", "0.6"))

    embedder = SentenceTransformer(embed_model)
    embedder.max_seq_length = 512
    embedder.default_prompt_name = None
    reranker = CrossEncoder(rr, max_length=512)

    def recall_at(ranked_ids, rel, k):
        rels = {d for d, s in rel.items() if s > 0}
        return len(set(ranked_ids[:k]) & rels) / len(rels) if rels else 0.0

    for name in datasets:
        d = ensure_dataset(name)
        corpus = {o["_id"]: o for o in load_jsonl(d / "corpus.jsonl")}
        queries = {o["_id"]: o["text"] for o in load_jsonl(d / "queries.jsonl")}
        qrels = load_qrels(d / "qrels" / "test.tsv")
        qids = [q for q in qrels if q in queries]
        doc_ids = list(corpus)
        doc_texts = [
            f"{corpus[i].get('title', '')}\n{corpus[i].get('text', '')}".strip()
            for i in doc_ids
        ]
        print(f"\n### {name}: corpus={len(doc_ids)} queries={len(qids)}", flush=True)
        doc_mat = np.asarray(
            embedder.encode(doc_texts, normalize_embeddings=True, batch_size=64),
            dtype=np.float32,
        )

        runs_base: dict[str, dict[str, float]] = {}
        runs_mq: dict[str, dict[str, float]] = {}
        rec_base, rec_mq = [], []
        for q in qids:
            qv = np.asarray(
                embedder.encode([queries[q]], normalize_embeddings=True)[0],
                dtype=np.float32,
            )
            base_rank = list(np.argsort(doc_mat @ qv)[::-1][:200])
            # PRF: expand toward the top prf_k initial hits, re-retrieve
            prf_vecs = doc_mat[base_rank[:prf_k]]
            eqv = rocchio(qv, prf_vecs, alpha, beta)
            exp_rank = list(np.argsort(doc_mat @ eqv)[::-1][:200])
            fused = rrf_fuse([base_rank, exp_rank])

            base_top = [int(i) for i in base_rank[:depth]]
            mq_top = [int(i) for i in fused[:depth]]
            rec_base.append(recall_at([doc_ids[i] for i in base_rank[:100]], qrels[q], 100))
            rec_mq.append(recall_at([doc_ids[i] for i in fused[:100]], qrels[q], 100))
            for top, runs in ((base_top, runs_base), (mq_top, runs_mq)):
                scores = reranker.predict([(queries[q], doc_texts[i]) for i in top])
                runs[q] = {doc_ids[top[j]]: float(scores[j]) for j in range(len(top))}

        def ndcg(runs):
            return sum(
                ndcg_at_k(sorted(runs[q], key=runs[q].get, reverse=True), qrels[q], 10)
                for q in qids
            ) / len(qids)

        dd = paired_delta(runs_mq, runs_base, qrels, qids)  # MQ - base
        sig = "n.s." if dd["lo"] <= 0 <= dd["hi"] else "SIGNIFICANT"
        print(f"  dense+rerank      nDCG@10={ndcg(runs_base):.4f}  Recall@100={np.mean(rec_base):.4f}", flush=True)
        print(f"  PRF+RRF+rerank    nDCG@10={ndcg(runs_mq):.4f}  Recall@100={np.mean(rec_mq):.4f}", flush=True)
        print(
            f"  paired dNDCG@10 (MQ-base)={dd['mean']:+.4f} "
            f"95%CI[{dd['lo']:+.4f},{dd['hi']:+.4f}] "
            f"win/tie/loss={dd['wins']}/{dd['ties']}/{dd['losses']} "
            f"exact-sign-p={dd['p']:.4f} ({sig})",
            flush=True,
        )


if __name__ == "__main__":
    main()

"""Direct paired A/B of two rerankers on the SAME candidates.

The compare.py grid runs one reranker per process, so it can't paired-test base
vs fine-tuned directly. This isolates the reranker cleanly: identical dense top-k
per query, only the cross-encoder swaps -> a proper paired nDCG@10 delta with a
bootstrap CI + sign test. Used to put formal significance on the B5 fine-tune.

    RR_A=BAAI/bge-reranker-v2-m3 RR_B=models/scifact-reranker-ft \
    PAIRED_DATASETS=scifact,nfcorpus python -m bench.paired_reranker

Reports delta = B - A (fine-tuned minus base): positive = the fine-tune helps.
"""

from __future__ import annotations

import os


def main() -> None:
    import gc

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from bench.compare import ensure_dataset, load_jsonl, load_qrels, paired_delta

    embed_model = os.environ.get("PAIRED_EMBED", "BAAI/bge-m3")
    rr_a = os.environ.get("RR_A", "BAAI/bge-reranker-v2-m3")
    rr_b = os.environ.get("RR_B", "models/scifact-reranker-ft")
    datasets = os.environ.get("PAIRED_DATASETS", "scifact,nfcorpus").split(",")
    depth = int(os.environ.get("PAIRED_DEPTH", "50"))
    max_len = int(os.environ.get("PAIRED_MAXLEN", "512"))

    embedder = SentenceTransformer(embed_model)
    embedder.max_seq_length = 512
    embedder.default_prompt_name = None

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
        # identical candidate set per query for BOTH rerankers (the paired design)
        cands: dict[str, list[int]] = {}
        for q in qids:
            qv = np.asarray(
                embedder.encode([queries[q]], normalize_embeddings=True)[0],
                dtype=np.float32,
            )
            cands[q] = [int(i) for i in np.argsort(doc_mat @ qv)[::-1][:depth]]

        def rerank_run(model_name: str) -> dict[str, dict[str, float]]:
            ce = CrossEncoder(model_name, max_length=max_len)
            runs: dict[str, dict[str, float]] = {}
            for q in qids:
                idx = cands[q]
                scores = ce.predict([(queries[q], doc_texts[i]) for i in idx])
                runs[q] = {doc_ids[idx[j]]: float(scores[j]) for j in range(len(idx))}
            del ce
            gc.collect()
            torch.cuda.empty_cache()
            return runs

        runs_a = rerank_run(rr_a)
        runs_b = rerank_run(rr_b)
        dd = paired_delta(runs_b, runs_a, qrels, qids)  # B - A (fine-tuned - base)
        sig = "n.s." if dd["lo"] <= 0 <= dd["hi"] else "SIGNIFICANT"
        print(f"  B={rr_b}", flush=True)
        print(f"  A={rr_a}", flush=True)
        print(
            f"  paired dNDCG@10 (B-A)={dd['mean']:+.4f} "
            f"95%CI[{dd['lo']:+.4f},{dd['hi']:+.4f}] "
            f"win/tie/loss={dd['wins']}/{dd['ties']}/{dd['losses']} "
            f"sign-p={dd['p']:.4f} ({sig})",
            flush=True,
        )


if __name__ == "__main__":
    main()

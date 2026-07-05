"""Lean reranker eval that fits a BIG reranker on a 16 GB GPU.

compare.py holds the embedder AND the reranker resident at once, so a 4B reranker
(~8 GB fp16) + BGE-M3 + desktop thrash the 16 GB card -> ~60x slowdown (a single
arm took 3.3 h). This harness avoids that: it (1) encodes + dense-retrieves ALL
datasets first, (2) FREES the embedder, (3) then loads the reranker(s) with a small
predict batch. Only the dense+rerank arm (the clean reranker isolation) is run.

Give one or two rerankers (comma-separated). With two, it prints a paired
nDCG@10 delta (exact sign test) between them on identical candidates -- the same
rigor as B5.

    RR=Qwen/Qwen3-Reranker-0.6B,Qwen/Qwen3-Reranker-4B RR_FP16=1 RR_BATCH=8 \
    RE_DATASETS=scifact,nfcorpus python -m bench.rerank_eval
"""

from __future__ import annotations

import os
import time


def main() -> None:
    import gc

    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from bench.compare import (
        ensure_dataset,
        load_jsonl,
        load_qrels,
        ndcg_at_k,
        paired_delta,
    )

    embed_model = os.environ.get("RE_EMBED", "BAAI/bge-m3")
    rerankers = os.environ.get("RR", "BAAI/bge-reranker-v2-m3").split(",")
    datasets = os.environ.get("RE_DATASETS", "scifact,nfcorpus").split(",")
    depth = int(os.environ.get("RE_DEPTH", "50"))
    batch = int(os.environ.get("RR_BATCH", "8"))
    fp16 = os.environ.get("RR_FP16") == "1"
    # ALWAYS validate throughput on a small cap first (RE_MAX_QUERIES) before a
    # full run -- a big reranker that thrashes 16 GB VRAM is ~60x slower, which is
    # only obvious after a few queries. 0 = all queries.
    max_q = int(os.environ.get("RE_MAX_QUERIES", "0"))

    # ---- phase 1: encode + dense-retrieve every dataset, then free the embedder
    embedder = SentenceTransformer(embed_model)
    embedder.max_seq_length = 512
    embedder.default_prompt_name = None
    staged: dict[str, dict] = {}
    for name in datasets:
        d = ensure_dataset(name)
        corpus = {o["_id"]: o for o in load_jsonl(d / "corpus.jsonl")}
        queries = {o["_id"]: o["text"] for o in load_jsonl(d / "queries.jsonl")}
        qrels = load_qrels(d / "qrels" / "test.tsv")
        qids = [q for q in qrels if q in queries]
        if max_q > 0:
            qids = qids[:max_q]
        doc_ids = list(corpus)
        doc_texts = [
            f"{corpus[i].get('title', '')}\n{corpus[i].get('text', '')}".strip()
            for i in doc_ids
        ]
        doc_mat = np.asarray(
            embedder.encode(doc_texts, normalize_embeddings=True, batch_size=64),
            dtype=np.float32,
        )
        cands, recall = {}, {}
        for q in qids:
            qv = np.asarray(
                embedder.encode([queries[q]], normalize_embeddings=True)[0],
                dtype=np.float32,
            )
            order = np.argsort(doc_mat @ qv)[::-1]
            cands[q] = [int(i) for i in order[:depth]]
            rels = {dd for dd, s in qrels[q].items() if s > 0}
            top100 = {doc_ids[i] for i in order[:100]}
            recall[q] = len(top100 & rels) / len(rels) if rels else 0.0
        staged[name] = dict(
            doc_ids=doc_ids, doc_texts=doc_texts, queries=queries,
            qrels=qrels, qids=qids, cands=cands, recall=recall,
        )
        print(f"  staged {name}: {len(doc_ids)} docs, {len(qids)} queries", flush=True)

    del embedder
    gc.collect()
    torch.cuda.empty_cache()
    print("embedder freed; reranking ...", flush=True)

    # ---- phase 2: rerank with each reranker (loaded one at a time, freed between)
    runs_by_rr: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    kw = {"model_kwargs": {"torch_dtype": torch.float16}} if fp16 else {}
    for rr in rerankers:
        model = CrossEncoder(rr, max_length=512, **kw)
        runs_by_rr[rr] = {}
        for name, s in staged.items():
            t0 = time.perf_counter()
            runs: dict[str, dict[str, float]] = {}
            ndcgs = []
            for q in s["qids"]:
                idx = s["cands"][q]
                scores = model.predict(
                    [(s["queries"][q], s["doc_texts"][i]) for i in idx],
                    batch_size=batch,
                )
                runs[q] = {s["doc_ids"][idx[j]]: float(scores[j]) for j in range(len(idx))}
                ranked = sorted(runs[q], key=runs[q].get, reverse=True)
                ndcgs.append(ndcg_at_k(ranked, s["qrels"][q], 10))
            runs_by_rr[rr][name] = runs
            rec = float(np.mean(list(s["recall"].values())))
            print(
                f"### {name}  reranker={rr}  nDCG@10={np.mean(ndcgs):.4f}  "
                f"Recall@100={rec:.4f}  ({time.perf_counter() - t0:.0f}s)",
                flush=True,
            )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # ---- phase 3: paired delta between two rerankers (B - A) on identical candidates
    if len(rerankers) == 2:
        a, b = rerankers
        for name, s in staged.items():
            dd = paired_delta(runs_by_rr[b][name], runs_by_rr[a][name], s["qrels"], s["qids"])
            sig = "n.s." if dd["lo"] <= 0 <= dd["hi"] else "SIGNIFICANT"
            print(
                f"paired {name}: {b} - {a} = {dd['mean']:+.4f} "
                f"95%CI[{dd['lo']:+.4f},{dd['hi']:+.4f}] "
                f"win/tie/loss={dd['wins']}/{dd['ties']}/{dd['losses']} "
                f"exact-sign-p={dd['p']:.4f} ({sig})",
                flush=True,
            )


if __name__ == "__main__":
    main()

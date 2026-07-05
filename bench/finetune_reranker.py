"""B5 — fine-tune the cross-encoder reranker from usage feedback.

The reranker is the ONE lever the benchmark study proved robustly moves nDCG
(+3-4 points, every system; see bench/RESULTS.md + PENDING.md). engram's unique
training signal for pushing it further is (query -> used-chunk) feedback: an agent
reports, via POST /feedback (MCP `mark_used`), which chunks it actually grounded
its answer on. Those are relevance POSITIVES a stateless RAG never records. This
module turns them into (query, positive, hard-negative) triples and fine-tunes the
CrossEncoder on them.

Two sources of positives:
  * engram's feedback log -- (query, used_chunk_ids). THE product path; needs
    real accumulated usage, so it can't be demonstrated offline yet.
  * a BEIR train split -- qrels as a stand-in for "the chunks that were used".
    A PROXY, wired here so the pipeline is runnable + measurable end-to-end today.

Hard negatives are the top-ranked retrieved chunks that were NOT used: the
reranker's current high-confidence mistakes, which carry the most training signal.

Honest scope: the BEIR-proxy demonstration measures an IN-DOMAIN fine-tune (train
split -> test split of the same dataset). That quantifies the mechanism and its
ceiling, NOT the cross-domain product value -- which only real feedback at volume
can establish. Measure the shipped model on a HELD-OUT dataset too (no-regression
gate) before trusting it. Run ALONE on the GPU (never alongside another bench).

    python -m bench.finetune_reranker            # mine scifact/train, fine-tune, save
    BENCH_RERANK_MODEL=<FT_OUT> python -m bench.compare   # measure the delta on test
"""

from __future__ import annotations

import os


def mine_triples(
    positives_by_query: dict[str, list[tuple[str, str]]],
    ranked_by_query: dict[str, list[tuple[str, str]]],
    negs_per_query: int = 4,
    max_rank: int = 50,
) -> list[tuple[str, str, str]]:
    """Build (query, positive_text, hard_negative_text) triples.

    positives_by_query: query -> [(doc_id, text), ...]  the used/relevant chunks
    ranked_by_query:    query -> [(doc_id, text), ...]  retrieval order, best first

    A hard negative is a highly-ranked retrieved chunk that is NOT one of the
    query's positives -- the reranker (or base retriever) surfaced it near the top
    but it wasn't used, so it is the most informative negative. We pair each
    positive with the `negs_per_query` hardest such negatives (scanning only the
    top `max_rank` of the ranking). Queries with no positives, or no non-positive
    candidate in range, contribute nothing.
    """
    triples: list[tuple[str, str, str]] = []
    for query, positives in positives_by_query.items():
        if not positives:
            continue
        pos_ids = {doc_id for doc_id, _ in positives}
        ranked = ranked_by_query.get(query, [])
        hard_negs = [
            text for doc_id, text in ranked[:max_rank] if doc_id not in pos_ids
        ][:negs_per_query]
        if not hard_negs:
            continue
        for _, pos_text in positives:
            for neg_text in hard_negs:
                triples.append((query, pos_text, neg_text))
    return triples


def _doc_text(corpus: dict, doc_id: str) -> str:
    o = corpus.get(doc_id, {})
    return f"{o.get('title', '')}\n{o.get('text', '')}".strip()


def main() -> None:
    import time

    import numpy as np
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.cross_encoder import (
        CrossEncoder,
        CrossEncoderTrainer,
        CrossEncoderTrainingArguments,
    )
    from sentence_transformers.cross_encoder.losses import MultipleNegativesRankingLoss

    from bench.compare import ensure_dataset, load_jsonl, load_qrels

    dataset = os.environ.get("FT_DATASET", "scifact")
    base = os.environ.get("FT_BASE_RERANKER", "BAAI/bge-reranker-v2-m3")
    embed_model = os.environ.get("FT_EMBED_MODEL", "BAAI/bge-m3")
    out_dir = os.environ.get("FT_OUT", f"models/{dataset}-reranker-ft")
    epochs = float(os.environ.get("FT_EPOCHS", "1"))
    max_rank = int(os.environ.get("FT_MAX_RANK", "50"))
    negs = int(os.environ.get("FT_NEGS", "4"))
    batch = int(os.environ.get("FT_BATCH", "8"))
    # train at the SAME max_length the reranker is evaluated at (compare.py /
    # paired_reranker.py use 512) so train/eval aren't mismatched -- a mismatch
    # decalibrates the fine-tuned scores. 256 is the low-VRAM fallback.
    max_len = int(os.environ.get("FT_MAXLEN", "512"))

    d = ensure_dataset(dataset)
    corpus = {o["_id"]: o for o in load_jsonl(d / "corpus.jsonl")}
    queries = {o["_id"]: o["text"] for o in load_jsonl(d / "queries.jsonl")}
    train_qrels = load_qrels(d / "qrels" / "train.tsv")
    qids = [q for q in train_qrels if q in queries]
    print(f"train queries={len(qids)} corpus={len(corpus)}", flush=True)

    # dense retrieval to source hard negatives (same embedder engram would use)
    print(f"encoding corpus with {embed_model} ...", flush=True)
    embedder = SentenceTransformer(embed_model)
    embedder.max_seq_length = 512
    embedder.default_prompt_name = None
    doc_ids = list(corpus)
    doc_texts = [_doc_text(corpus, i) for i in doc_ids]
    t0 = time.perf_counter()
    doc_mat = embedder.encode(
        doc_texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
    )
    q_mat = embedder.encode(
        [queries[q] for q in qids], normalize_embeddings=True, batch_size=64,
        show_progress_bar=False,
    )
    print(f"encoded in {time.perf_counter() - t0:.0f}s", flush=True)

    # the embedder is only needed for hard-negative mining, not training -- free
    # its ~2 GB of VRAM before the reranker + optimizer states load (16 GB is tight)
    import gc

    import torch

    del embedder
    gc.collect()
    torch.cuda.empty_cache()

    doc_mat = np.asarray(doc_mat, dtype=np.float32)
    ranked_by_query: dict[str, list[tuple[str, str]]] = {}
    positives_by_query: dict[str, list[tuple[str, str]]] = {}
    for row, q in enumerate(qids):
        sims = doc_mat @ np.asarray(q_mat[row], dtype=np.float32)
        top = np.argsort(sims)[::-1][:max_rank]
        ranked_by_query[queries[q]] = [(doc_ids[i], doc_texts[i]) for i in top]
        rels = [did for did, s in train_qrels[q].items() if s > 0 and did in corpus]
        positives_by_query[queries[q]] = [(did, _doc_text(corpus, did)) for did in rels]

    triples = mine_triples(positives_by_query, ranked_by_query, negs, max_rank)
    print(f"mined {len(triples)} (query, +, -) triples", flush=True)
    if not triples:
        raise SystemExit("no triples mined -- check the train split / qrels")

    train_ds = Dataset.from_dict({
        "query": [t[0] for t in triples],
        "positive": [t[1] for t in triples],
        "negative": [t[2] for t in triples],
    })

    model = CrossEncoder(base, max_length=max_len)  # match eval length (see above)
    loss = MultipleNegativesRankingLoss(model)
    args = CrossEncoderTrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=True,
        optim="adafactor",  # no per-param Adam moments -> ~4.5 GB less than adamw
        logging_steps=50,
        save_strategy="no",
        report_to=[],
    )
    print(f"fine-tuning {base} -> {out_dir} ({epochs} epoch/s) ...", flush=True)
    CrossEncoderTrainer(model=model, args=args, train_dataset=train_ds, loss=loss).train()
    model.save_pretrained(out_dir)
    print(f"saved fine-tuned reranker to {out_dir}", flush=True)
    print(
        f"measure it:  BENCH_RERANK_MODEL={out_dir} "
        f"BENCH_DATASETS={dataset},nfcorpus python -m bench.compare",
        flush=True,
    )


if __name__ == "__main__":
    main()

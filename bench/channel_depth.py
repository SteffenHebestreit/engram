"""Do the summary/keywords vector channels earn their cost, and how deep to rerank?

Runs engram's real search() over BEIR with the default metadata (YAKE keywords, lead
sentences) for 1, 2 and 3 vector channels at several depths. Texts are embedded once
and every (query, document) pair is scored once, so all configurations are judged by
identical scores and differ only in what they put in front of the reranker.

    BENCH_DATASETS=scifact,nfcorpus python -m bench.channel_depth     # needs a GPU
"""

import asyncio
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from bench.compare import (
    DATASETS,
    ensure_dataset,
    load_jsonl,
    load_qrels,
    ndcg_at_k,
    paired_delta,
    recall_at_k,
)

EMBED_MODEL = os.environ.get("BENCH_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("BENCH_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
MAX_QUERIES = int(os.environ.get("BENCH_MAX_QUERIES", "0"))
DEPTHS = ((12, 15), (12, 30), (30, 30), (30, 50))  # (top_k_per_index, rerank_top_k)


def _metadata(text: str) -> tuple[list[str], str]:
    from engram.core.llm import get_extractor

    result = asyncio.run(get_extractor("yake")(None, text))
    return result.keywords, result.summary


def _channels(count: int) -> list[dict]:
    names = (("content", "text", 1.0), ("summary", "summary", 0.9), ("keywords", "keywords", 0.8))
    return [
        {"name": name, "index": f"chunk_{name}_idx", "embedding_prop": f"{name}_embedding",
         "source": source, "weight": weight}
        for name, source, weight in names[:count]
    ]


CONFIGS = {
    f"{n} channel{'s' * (n > 1)}, fetch {k}, rerank {r}": {
        "vector_channels": _channels(n), "top_k_per_index": k, "rerank_top_k": r,
        "reranker_strategy": "local", "autocut_enabled": False, "final_top_k": 10,
    }
    for k, r in DEPTHS for n in (3, 2, 1)
}


async def main() -> None:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from engram.core import search as search_mod
    from engram.core.rerank import RERANKERS
    from engram.stores.store_engramdb import EngramDBStore

    half = {"torch_dtype": torch.float16}
    embedder = SentenceTransformer(EMBED_MODEL, model_kwargs=half)
    embedder.max_seq_length = 512
    cross_encoder = CrossEncoder(RERANK_MODEL, max_length=512, model_kwargs=half)
    scores: dict[tuple[str, str], float] = {}
    vectors: dict[str, np.ndarray] = {}

    def encode(texts: list[str]) -> np.ndarray:
        return embedder.encode([t or " " for t in texts], normalize_embeddings=True, batch_size=64)

    async def rerank(client, query, texts):
        new = [t for t in texts if (query, t) not in scores]
        if new:
            predicted = cross_encoder.predict([(query, t) for t in new], batch_size=64)
            for t, s in zip(new, predicted, strict=True):
                scores[query, t] = float(s)
        return [scores[query, t] for t in texts]

    async def embed_text(client, text):
        return vectors[text].tolist()

    RERANKERS.register("local", rerank)
    search_mod.embed_text = embed_text
    runs: dict[str, dict] = {c: {} for c in CONFIGS}
    qrels: dict = {}
    for name in DATASETS:
        started = time.time()
        folder = ensure_dataset(name)
        corpus = load_jsonl(folder / "corpus.jsonl")
        judged = {
            q: {d: s for d, s in docs.items() if s > 0}
            for q, docs in load_qrels(folder / "qrels" / "test.tsv").items()
        }
        queries = {
            q["_id"]: q["text"] for q in load_jsonl(folder / "queries.jsonl") if judged.get(q["_id"])
        }
        queries = dict(list(queries.items())[: MAX_QUERIES or None])
        texts = [f"{d.get('title', '')}\n{d['text']}".strip() for d in corpus]
        with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
            meta = list(pool.map(_metadata, texts, chunksize=64))
        views = {
            "content_embedding": encode(texts),
            "summary_embedding": encode([summary for _, summary in meta]),
            "keywords_embedding": encode([", ".join(keywords) for keywords, _ in meta]),
        }
        vectors.update(zip(queries.values(), encode(list(queries.values())), strict=True))
        store = EngramDBStore()
        for i, doc in enumerate(corpus):
            await store.save_document(doc["_id"], "", ["bench"], [{
                "id": f"{doc['_id']}:0", "seq": 0, "text": texts[i],
                "keywords": meta[i][0], "summary": meta[i][1],
                "embeddings": {prop: v[i] for prop, v in views.items()},
            }])
        qrels.update({(name, q): judged[q] for q in queries})
        print(f"\n== {name}: {len(corpus)} docs, {len(queries)} queries", flush=True)
        for config, tuning in CONFIGS.items():
            for qid, text in queries.items():
                hits = await search_mod.search(store, None, text, tuning=tuning)
                # rank order as the score: equal rerank scores keep engram's order
                runs[config][name, qid] = {h.document_id: -i for i, h in enumerate(hits)}
            ranked = {q: list(r) for q, r in runs[config].items() if q[0] == name}
            ndcg = np.mean([ndcg_at_k(r, qrels[q], 10) for q, r in ranked.items()])
            recall = np.mean([recall_at_k(r, qrels[q], 10) for q, r in ranked.items()])
            print(f"{config:36s} nDCG@10 {ndcg:.4f}  R@10 {recall:.4f}", flush=True)
        print(f"({time.time() - started:.0f}s)", flush=True)

    print(f"\n== all {len(qrels)} queries, paired difference in nDCG@10 [95% CI], sign test")
    baseline = next(iter(CONFIGS))
    for config in CONFIGS:
        for other in dict.fromkeys((baseline, "3 channels" + config[config.index(","):])):
            if config != other:
                p = paired_delta(runs[config], runs[other], qrels, list(qrels))
                print(f"{config:36s} vs {other:32s} {p['mean']:+.4f} "
                      f"[{p['lo']:+.4f}, {p['hi']:+.4f}] p={p['p']:.3f}")


if __name__ == "__main__":
    asyncio.run(main())

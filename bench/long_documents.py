"""Do the summary/keywords vector channels earn their cost on LONG documents?

`channel_depth.py` answers that for abstracts, which are one chunk each. Here every
document is cut by engram's own chunker into many chunks that share a topic, so the
search has to find the right part of the right document. Real search(), 1, 2 and 3
vector channels, same chunks, same metadata, identical rerank scores.

    nq     Google questions over whole Wikipedia articles; right = the chunk that
           holds the passage an annotator marked
    squad  questions over whole Wikipedia articles, put together again from the
           SQuAD paragraphs; right = the chunk that holds the answer
    qmsum  meeting transcripts; right = the meeting
    mldr   long German web pages (MLDR); right = the page

    python -m bench.long_documents                       # needs a GPU
    BENCH_METADATA=llm python -m bench.long_documents    # summaries and keywords by an LLM,
        # the one engram is configured for (LLM_API_BASE, LLM_MODEL, EXTRACTION_*)
"""

import asyncio
import gzip
import json
import os
import random
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bench.compare import ndcg_at_k, paired_delta

EMBED_MODEL = os.environ.get("BENCH_EMBED_MODEL", "BAAI/bge-m3")
RERANK_MODEL = os.environ.get("BENCH_RERANK_MODEL", "BAAI/bge-reranker-v2-m3")
METADATA = os.environ.get("BENCH_METADATA", "yake")  # yake | llm
METADATA_CACHE = os.environ.get("BENCH_METADATA_CACHE")  # keeps the LLM's answers here
CORPORA = os.environ.get("BENCH_DATASETS", "nq,squad,qmsum,mldr").split(",")
QUERIES = int(os.environ.get("BENCH_MAX_QUERIES", "600"))
DOCS = int(os.environ.get("BENCH_MAX_DOCS", "1200"))
OUT = os.environ.get("BENCH_OUT")  # writes every ranking here

# (id, question, document id, passage that answers it or None)
Query = tuple[str, str, str, str | None]


def _hf(repo: str, name: str) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, name, repo_type="dataset"))


def _jsonl(path: Path) -> list[dict]:
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def load_nq() -> tuple[dict[str, str], list[Query]]:
    docs, queries = {}, []
    for i, row in enumerate(_jsonl(_hf("sentence-transformers/NQ-retrieval", "dev.jsonl.gz"))):
        parts: list[str] = []
        for part in row["candidates"]:  # cells and list items repeat the element around them
            if not parts or part not in parts[-1]:
                parts.append(part)
        text = f"{row['title']}\n\n" + "\n\n".join(parts)
        if len(text) < 8000 or row["title"] in docs:
            continue
        docs[row["title"]] = text
        gold = [row["candidates"][a] for a in row["long_answers"]]
        if gold and len(gold[0].split()) >= 15:
            queries.append((f"nq{i}", row["question"], row["title"], gold[0]))
    return docs, queries


def load_squad() -> tuple[dict[str, str], list[Query]]:
    import pandas as pd

    rows = pd.read_parquet(_hf("rajpurkar/squad", "plain_text/train-00000-of-00001.parquet"))
    docs, queries = {}, []
    for title, group in rows.groupby("title"):
        docs[title] = f"{title.replace('_', ' ')}\n\n" + "\n\n".join(group["context"].unique())
        for row in group.itertuples():
            start = int(row.answers["answer_start"][0])
            around = row.context[max(0, start - 80) : start + 120]
            passage = " ".join(around.split()[1:-1])  # the cut words at both ends
            queries.append((row.id, row.question.strip(), title, passage))
    return docs, queries


def load_qmsum() -> tuple[dict[str, str], list[Query]]:
    corpus, queries, qrels = (
        _jsonl(_hf("dwzhu/LongEmbed", f"qmsum/{name}.jsonl"))
        for name in ("corpus", "queries", "qrels")
    )
    meeting = {row["qid"]: row["doc_id"] for row in qrels}
    return (
        {row["doc_id"]: row["text"] for row in corpus},
        [(q["qid"], q["text"], meeting[q["qid"]], None) for q in queries],
    )


def load_mldr() -> tuple[dict[str, str], list[Query]]:
    docs, queries = {}, []
    for part in ("dev", "test"):
        for row in _jsonl(_hf("Shitao/MLDR", f"mldr-v1.0-de/{part}.jsonl.gz")):
            page = row["positive_passages"][0]
            for passage in (page, *row["negative_passages"][:2]):
                docs[passage["docid"]] = passage["text"]
            queries.append((row["query_id"], row["query"], page["docid"], None))
    return docs, queries


LOADERS = {"nq": load_nq, "squad": load_squad, "qmsum": load_qmsum, "mldr": load_mldr}
LANGUAGE = {"mldr": "de"}


def sample(docs: dict[str, str], queries: list[Query]) -> tuple[dict[str, str], list[Query]]:
    """QUERIES questions, their documents, and others up to DOCS as distractors. If the
    questions need more documents than DOCS, only questions about DOCS documents."""
    rnd = random.Random(0)
    asked = {q[2] for q in queries}
    if len(asked) > DOCS and QUERIES > DOCS:
        asked = set(rnd.sample(sorted(asked), DOCS))
        queries = [q for q in queries if q[2] in asked]
    queries = rnd.sample(queries, min(QUERIES, len(queries)))
    asked = {q[2] for q in queries}
    others = sorted(set(docs) - asked)
    keep = asked | set(rnd.sample(others, max(0, min(len(others), DOCS - len(asked)))))
    return {d: t for d, t in docs.items() if d in keep}, queries


def chunks_with(passage: str, chunks: list[str]) -> list[int]:
    """The chunks that hold at least half of the passage, else the one with most of it."""
    words = passage.split()
    runs = [" ".join(words[i : i + 6]) for i in range(0, max(1, len(words) - 5), 3)]
    share = [
        sum(run in text for run in runs) / len(runs)
        for text in (" ".join(chunk.split()) for chunk in chunks)
    ]
    best = max(share)
    return [i for i, s in enumerate(share) if s and s >= min(0.5, best)]


def _yake(texts: list[str], language: str) -> list[tuple[list[str], str]]:
    from engram.config import get_settings
    from engram.core.llm import get_extractor

    async def extract() -> list[tuple[list[str], str]]:
        # one event loop for all of them: on Windows each one takes a network port
        found = [await get_extractor("yake")(None, text) for text in texts]
        return [(f.keywords, f.summary) for f in found]

    os.environ["KEYWORD_LANGUAGE"] = language
    get_settings.cache_clear()
    return asyncio.run(extract())


def yake_metadata(texts: list[str], language: str) -> list[tuple[list[str], str]]:
    parts = [texts[i : i + 200] for i in range(0, len(texts), 200)]
    with ProcessPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        done = pool.map(_yake, parts, [language] * len(parts))
        return [found for part in done for found in part]


async def llm_metadata(texts: list[str]) -> list[tuple[list[str], str]]:
    """engram's own LLM extractor, EXTRACTION_CONCURRENCY requests at a time."""
    import httpx

    from engram.config import get_settings
    from engram.core import llm

    cache = Path(METADATA_CACHE) if METADATA_CACHE else None
    known: dict[str, tuple[list[str], str]] = {}
    if cache and cache.exists():
        known = {row["text"]: (row["keywords"], row["summary"]) for row in _jsonl(cache)}
    failed = 0

    async def fall_back(client, text):  # what the extractor calls if the LLM fails
        nonlocal failed
        failed += 1
        if failed > 20 and failed > len(known) / 10:
            raise SystemExit("the LLM fails too often, see the log")
        return await yake(client, text)

    async def extract(client: httpx.AsyncClient, text: str) -> None:
        async with slots:
            before = failed
            found = await llm.extract_metadata(client, text)
        known[text] = (found.keywords, found.summary)
        if cache and failed == before:
            row = {"text": text, "keywords": found.keywords, "summary": found.summary}
            with cache.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")

    slots = asyncio.Semaphore(get_settings().extraction_concurrency)
    yake, llm.extract_yake = llm.extract_yake, fall_back
    new = [t for t in dict.fromkeys(texts) if t not in known]
    try:
        async with httpx.AsyncClient() as client:
            await asyncio.gather(*(extract(client, t) for t in new))
    finally:
        llm.extract_yake = yake
    print(f"  LLM metadata: {len(new)} chunks asked, {failed} by YAKE instead", flush=True)
    return [known[t] for t in texts]


def _channels(count: int) -> list[dict]:
    names = (("content", "text", 1.0), ("summary", "summary", 0.9), ("keywords", "keywords", 0.8))
    return [
        {"name": name, "index": f"chunk_{name}_idx", "embedding_prop": f"{name}_embedding",
         "source": source, "weight": weight}
        for name, source, weight in names[:count]
    ]


def _config(channels: int, **tuning) -> dict:
    return {"vector_channels": _channels(channels), "reranker_strategy": "local", **tuning}


_TEN = {"autocut_enabled": False, "final_top_k": 10}
CONFIGS = {
    "3 channels": _config(3, **_TEN),
    "2 channels": _config(2, **_TEN),
    "1 channel": _config(1, **_TEN),
    "3 channels, rerank 30": _config(3, rerank_top_k=30, **_TEN),
    "1 channel, rerank 30": _config(1, rerank_top_k=30, **_TEN),
    # exactly what a caller gets by default: at most 8 hits, cut at a score cliff
    "3 channels, as shipped": _config(3),
    "1 channel, as shipped": _config(1),
}
PAIRS = (
    ("1 channel", "3 channels"), ("2 channels", "3 channels"), ("1 channel", "2 channels"),
    ("1 channel, rerank 30", "3 channels, rerank 30"),
)


async def main() -> None:
    import torch
    from sentence_transformers import CrossEncoder, SentenceTransformer

    from engram.config import get_settings
    from engram.core import search as search_mod
    from engram.core.chunking import get_chunker
    from engram.core.rerank import RERANKERS
    from engram.stores.store_engramdb import EngramDBStore

    settings = get_settings()
    data = {name: sample(*LOADERS[name]()) for name in CORPORA}
    chunker = get_chunker(settings.chunk_strategy)
    chunked = {
        name: {d: chunker(text, settings) for d, text in docs.items()}
        for name, (docs, _) in data.items()
    }
    metadata = {}
    for name, docs in chunked.items():
        texts = [c for chunks in docs.values() for c in chunks]
        started = time.time()
        if METADATA == "llm":
            metadata[name] = await llm_metadata(texts)
        else:
            metadata[name] = yake_metadata(texts, LANGUAGE.get(name, "en"))
        print(f"{name}: {len(docs)} documents, {len(texts)} chunks, "
              f"metadata {time.time() - started:.0f}s", flush=True)

    half = {"torch_dtype": torch.float16}
    embedder = SentenceTransformer(EMBED_MODEL, model_kwargs=half)
    embedder.max_seq_length = 1024  # a chunk always fits
    cross_encoder = CrossEncoder(RERANK_MODEL, max_length=1024, model_kwargs=half)
    scores: dict[tuple[str, str], float] = {}
    vectors: dict[str, np.ndarray] = {}

    def encode(texts: list[str]) -> np.ndarray:
        return embedder.encode([t or " " for t in texts], normalize_embeddings=True, batch_size=64)

    async def rerank(client, query, texts):
        new = [t for t in texts if (query, t) not in scores]
        if new:
            predicted = cross_encoder.predict([(query, t) for t in new], batch_size=64)
            scores.update({(query, t): float(s) for t, s in zip(new, predicted, strict=True)})
        return [scores[query, t] for t in texts]

    async def embed_text(client, text):
        return vectors[text].tolist()

    RERANKERS.register("local", rerank)
    search_mod.embed_text = embed_text
    runs: dict[str, dict] = {c: {} for c in CONFIGS}
    qrels: dict = {}
    for name in CORPORA:
        started = time.time()
        queries = data[name][1]
        texts = [c for chunks in chunked[name].values() for c in chunks]
        views = {
            "content_embedding": encode(texts),
            "summary_embedding": encode([summary for _, summary in metadata[name]]),
            "keywords_embedding": encode([", ".join(k) or s for k, s in metadata[name]]),
        }
        questions = list(dict.fromkeys(q[1] for q in queries))
        vectors.update(zip(questions, encode(questions), strict=True))
        store = EngramDBStore(ann_threshold=10**9)  # exact search
        i = 0
        for doc, chunks in chunked[name].items():
            rows = []
            for seq, text in enumerate(chunks):
                rows.append({
                    "id": f"{doc}:{seq}", "seq": seq, "text": text,
                    "keywords": metadata[name][i][0], "summary": metadata[name][i][1],
                    "embeddings": {prop: v[i] for prop, v in views.items()},
                })
                i += 1
            await store.save_document(doc, "", ["bench"], rows)
        by_chunk = {}
        for qid, _, doc, passage in queries:
            right = chunks_with(passage, chunked[name][doc]) if passage else None
            by_chunk[qid] = right is not None
            ids = [f"{doc}:{seq}" for seq in right] if passage else [doc]
            qrels[name, qid] = dict.fromkeys(ids, 1)
        assert all(qrels[name, q[0]] for q in queries), "a passage is in no chunk"
        print(f"\n== {name}: {len(texts)} chunks, {len(queries)} queries "
              f"(embedded in {time.time() - started:.0f}s)", flush=True)
        for config, tuning in CONFIGS.items():
            for qid, question, _, _ in queries:
                hits = await search_mod.search(store, None, question, tuning=tuning)
                ids = [h.chunk_id if by_chunk[qid] else h.document_id for h in hits]
                runs[config][name, qid] = {h: -i for i, h in enumerate(dict.fromkeys(ids))}
            mine = [q for q in qrels if q[0] == name]
            ndcg = np.mean([ndcg_at_k(list(runs[config][q]), qrels[q], 10) for q in mine])
            shown = np.mean([bool(runs[config][q].keys() & qrels[q].keys()) for q in mine])
            print(f"{config:24s} nDCG@10 {ndcg:.4f}  right one shown {100 * shown:.1f} %", flush=True)
        print(f"({time.time() - started:.0f}s)", flush=True)
        if OUT:
            dump = {c: {"|".join(q): list(r) for q, r in run.items()} for c, run in runs.items()}
            dump["right"] = {"|".join(q): list(r) for q, r in qrels.items()}
            Path(OUT).write_text(json.dumps(dump), encoding="utf-8")

    print("\n== paired difference in nDCG@10 [95% CI], better/worse queries, sign test")
    for one, other in PAIRS:
        for name in (*CORPORA, "all"):
            mine = [q for q in qrels if name in ("all", q[0])]
            p = paired_delta(runs[one], runs[other], qrels, mine)
            print(f"{one:20s} - {other:22s} {name:6s} n={len(mine):4d} {p['mean']:+.4f} "
                  f"[{p['lo']:+.4f}, {p['hi']:+.4f}]  {p['wins']}/{p['losses']}  p={p['p']:.3f}")
    print("\n== right one shown, as shipped")
    for name in (*CORPORA, "all"):
        mine = [q for q in qrels if name in ("all", q[0])]
        found = [
            Counter(
                (bool(runs["1 channel, as shipped"][q].keys() & qrels[q].keys()),
                 bool(runs["3 channels, as shipped"][q].keys() & qrels[q].keys()))
                for q in mine
            )
        ][0]
        print(f"{name:6s} only with 1 channel {found[True, False]}, only with 3 {found[False, True]}, "
              f"both {found[True, True]}, neither {found[False, False]}")


if __name__ == "__main__":
    asyncio.run(main())

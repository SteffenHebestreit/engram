<p align="center">
  <img src="logo.svg" alt="engram" width="480">
</p>

**A retrieval engine for agents: parity retrieval quality in a single embedded process — faster and far more memory-efficient than a server-backed stack.**

engram matches the quality of a well-tuned hybrid(dense + BM25) + rerank pipeline
— CI- and significance-tested, see [Benchmarks](#benchmarks) — and wins on
**performance and deployment**:

- **Parity quality, honestly measured.** Ties a tuned hybrid + rerank baseline
  *and* the Neo4j backend on single-hop and multi-hop BEIR (bootstrap CIs + paired
  sign tests). No quality-superiority claims — just verified parity.
- **Embedded, no server.** The `engramdb` backend runs **in-process**: the fastest
  backend at every scale, with a **~32× smaller vector index** (b1 quantization;
  the full-precision vectors it rescores with stay in memory) and
  **~2× faster multi-hop** than Neo4j running its former PPR default (since
  removed for everyone) — at the same quality.
- **Pluggable store.** Or run the identical pipeline on **Neo4j** (graph + GDS) or
  **PostgreSQL + pgvector** — pick by scale and the infra you already run.
- **Built for agents.** An **MCP server**, multi-tenant isolation with **swarm
  scope-sets** (a search may read several scopes at once — an agent's private
  memory plus its swarm's shared memory — with 0% cross-scope leakage), recency,
  and an opt-in agent-memory write-path (`/feedback`), over a hybrid + graph +
  cross-encoder pipeline.

---

### Why the name

An *engram* is the physical trace a memory leaves in a brain. That's what
ingestion leaves here: not a row in an index, but a structured imprint
(linked, labelled, embedded) that search can later *re-activate*. It
unpacks into exactly what it is —
**E**dge · **N**ode · **G**enerative · **R**etrieval · **A**ugmented · **M**emory:

- **Edge + Node**, the graph: chunks, documents and keywords wired by `PART_OF`, `NEXT_CHUNK` and `HAS_KEYWORD`.
- **Generative · Retrieval · Augmented**, the RAG, hiding in plain sight inside en**GRA**m.
- **Memory**, the engram itself: a trace you re-activate, not a row you look up.

Under the hood: search by meaning and by words, a knowledge graph, and a scoring pipeline
built from ideas retrieval research says work (HyDE, DBSF convex fusion, graph
proximity, MMR, median-proximity scoring, cross-encoder reranking) — in one small,
readable FastAPI service, over a pluggable store (embedded **engramdb** / Neo4j /
pgvector).

---

## The big picture

```
        INGESTION  -  reading & remembering
        ─────────────────────────────────────
 document ──► split into pages ──► keywords + a summary per page  (no LLM by default)
                                         │
                                         ▼
                       1 embedding per page (of its text)
                                         │
                                         ▼
               ┌─────────────────────────────────────────────┐
               │   the store (embedded engramdb by default,  │
               │              or Neo4j / pgvector)           │
               │   ●──next──►●──next──►●──next──►●  (order)  │
               │   │         │                   │           │
               │   └────┐    └───┐    ┌──────────┘           │
               │        ▼        ▼    ▼                      │
               │         (shared keyword nodes)              │
               └─────────────────────────────────────────────┘

        SEARCH  -  recalling & judging
        ─────────────────────────────────────
 question ─► 2 librarians ─► fair      ─► neighbour  ─► crowd
             in parallel     grading      walk           check
             (meaning,       (DBSF +      (graph +       (median)
              words)          fusion)      decay)           │
                                              │             ▼
                              diverse shortlist (MMR) ──► expert judge (reranker)
                                                                  │
                                                                  ▼
                                                 stop at the quality cliff (autocut)
```

---

## How a document is remembered

When you feed a document in, it isn't just stored, it's *studied*:

1. **Pages, not piles.** The text is split into paragraph/sentence-aligned
   chunks (~1800 characters) — with **no overlap** by default: the `NEXT_CHUNK`
   graph below recovers a hit's neighbours at read time, so the seam context
   overlap would duplicate is already retrieved (see "Why engram barely cares
   about chunk size or overlap" further down).

2. **Name tags per page.** Every chunk gets a set of **keywords** and a
   short **summary** — by default with **no LLM**: keywords come from
   statistical extraction (YAKE) and the summary is the page's lead sentence,
   so ingestion needs no chat model and isn't bottlenecked on per-chunk
   generation. (Documents not only in English? Set
   `KEYWORD_LANGUAGE`, e.g. `de,en`.)
   (Want a sharper, abstractive gist? `METADATA_EXTRACTOR=default`
   has an LLM write them instead — an opt-in upgrade, not a measured one.)
   The keywords become the threads in step 4, and the word search reads the
   summary along with the text. **Embedded is only the text itself.** Embeddings
   of the summary and the keywords can be switched on
   (`SUMMARY_CHANNEL_ENABLED`, `KEYWORDS_CHANNEL_ENABLED`), but in the benchmarks
   on short and long documents they did not make the results better, and often
   made them worse, at three times the cost
   ([bench/RESULTS.md](bench/RESULTS.md) §1h, §1i).

3. **A thread through the book.** Chunks are linked in reading order with
   *directional* `NEXT_CHUNK` edges: every page knows which page comes
   **before** it and which comes **after**. Context is never lost.

4. **Colored threads across books.** Keywords become shared graph nodes. Two
   chunks in completely different documents that both talk about "load
   balancing" are physically connected, colored threads running through the
   whole library.

```
   Document A:  ●──►●──►●──►●           ● = chunk
                    │       │
                    ◆ "kubernetes" ──┐   ◆ = shared keyword node
                    │                 │
   Document B:  ●──►●──►●──►●─────────┘
```

---

## How an answer is found

Nine steps, each one earning its place.

### 1. Imagine the answer first (HyDE — opt-in)

Short questions are terrible search probes: *"alpha decay?"* looks nothing
like a paragraph that answers it. With `HYDE_ENABLED=true`, the LLM first
**dreams up a plausible answer** for short queries, and we search with *that*.
It's like a detective sketching the suspect before scanning the crowd. It's
**off by default**: no benchmark measured it as a lift (query expansion washes
out under the terminal reranker — RESULTS §1g), it costs an LLM round trip,
and keeping it off means the default setup needs no chat LLM at all. (Enabled
with the LLM down? We silently fall back to the plain question, search never
breaks.)

### 2. Two librarians search in parallel

Your query runs against **two channels at once**:

| Librarian | Looks at | Catches |
|---|---|---|
| Content | full chunk-text embedding | detailed semantic matches |
| Fulltext (BM25) | the literal words | exact terms, names, error codes |

The second matters more than people think: embeddings are great at meaning but
terrible at `ERR_SSL_VERSION_MISMATCH`. The lexical librarian never misses an
exact string.

### 3. Fair grading (DBSF normalization)

Each librarian grades differently: one is generous, one is harsh, one had a
single favourite that dwarfs everything else. Before mixing opinions, each
channel's scores are **normalized against their own distribution** (z-score,
clipped at ±3σ). A single freak outlier can no longer crush everyone else's
grades to the floor: a grading curve that survives the one student who broke
the exam.

### 4. Votes add up (convex fusion)

The normalized opinions are then **summed** with weights, not max-picked. A page
that both librarians liked beats a page only one of them liked. **Agreement is
evidence.** (Research agrees: tuned convex score combinations beat rank-only
fusion.)

> **Optional third signal — learned-sparse (`SPARSE_ENABLED`, off by default).**
> engram already runs **BGE-M3**, which emits a SPLADE-style *learned-sparse*
> term-weight vector alongside its dense one — and normally throws it away. Turn
> it on and each chunk's sparse weights are stored at ingest and dotted against
> the query's at search time, folding an **exact-term** score (rare entities,
> IDs, numbers the dense vector smooths away) into the fused score. Opt-in, no
> extra index, degrades to a no-op if the endpoint is down.
>
> **Measured honestly:** at engram's **default rerank depth (15)** sparse is a
> **clear win on SciFact — +1.1 nDCG@10 / +1.8 recall@10** (`engram+sparse` 0.7428
> is the best config measured), smaller-but-positive on NFCorpus (+0.25 nDCG),
> never a regression; with the reranker *off* it lifts the fused ranking
> **+1.6 / +2.3**. It only washes out at an artificially **deep** rerank depth
> (100), where the cross-encoder re-scores nearly the whole pool from text — the
> mechanism is that sparse improves the *shortlist*, so it pays off exactly when
> the shortlist is the bottleneck (the realistic case). Still **opt-in** (it needs
> a multi-output endpoint — see [deploy/bge-m3](deploy/bge-m3)) but **recommended
> when available**. Full four-config breakdown + mechanism:
> [bench/RESULTS.md](bench/RESULTS.md) §1c.

### 5. Read the neighbouring pages

The best hits become **seeds**, and the graph wakes up. We walk the
`NEXT_CHUNK` chain up to 3 hops **backwards and forwards** (the answer's
setup often lives on the *previous* page, its conclusion on the *next*), and
follow keyword threads to related chunks in other documents.

> **Why engram barely cares about chunk size or overlap.** Naive RAG obsesses
> over chunking — optimal size, overlap windows, semantic splitting — because a
> flat vector store has *no way to recover context that fell across a boundary*.
> engram does: if an answer spans two chunks, it retrieves **both** via this
> `NEXT_CHUNK` walk. So **overlap is redundant** (the neighbour is already pulled
> in — engram defaults `CHUNK_OVERLAP_CHARS=0`) and **semantic chunking is
> largely unnecessary** (a split passage is stitched back at retrieval). Chunking
> goes from a fragile tuning problem to a robustness property — and
> `GET /chunks/{id}/context` lets the agent widen the window on demand.

### 6. How far did we wander? (graph proximity)

How relevant is a neighbour, really? Every expanded sibling carries a
**graph proximity** value (1.0 = direct hit, lower = further away): sequence
neighbours fade per hop (`0.7^distance` by default), keyword siblings start
from a base plus a per-shared-keyword bonus. Simple, transparent, and — this
is the measured part — **as good as it gets**: we benchmarked the fancy
alternative (Personalized PageRank activation spreading over the graph, GDS
plugin and all) on saturated *and* non-saturated multi-hop sets, and it added
**zero quality over this decay table while eating ~65% of store latency at
20k documents**. So PPR was removed, and the honest fixed table stayed
(see [docs/engram-db.md](docs/engram-db.md) for the full measurement).

### 7. The crowd check (median proximity)

*Our signature move.* Take every candidate's embedding and compute the
**element-wise median vector**, the center of gravity of everything the
search found. Candidates close to that center get a boost; lonely outliers
that drifted in on a fluke get politely down-weighted. If twenty results talk
about Kubernetes and one talks about cooking, the crowd has spoken.

### 8. The total score

```
total = 0.55 × retrieval   (what the librarians agreed on)
      + 0.30 × median      (how central to the crowd)
      + 0.15 × proximity   (how much ink reached it)
```

### 9. A diverse panel, then the expert judge

- **MMR shortlist**: we don't send fifteen near-identical neighbouring pages
  to the final round. Each shortlist seat goes to the candidate that is
  *relevant AND different* from those already seated. A panel, not an echo
  chamber.
- **Cross-encoder reranker**: a model that reads your query and each finalist
  *together*, word by word. The slow, careful expert who only judges the
  shortlist.
- **Autocut**: results are returned **until the quality falls off a cliff**.
  Scores go `0.95, 0.93, 0.91, ... 0.30`? We stop before the 0.30. You get five
  great answers, never eight padded ones.

And when a result needs more context, `GET /chunks/{id}/context` instantly
hands you the pages before and after it. The graph already knows the way.

---

## Quickstart

**You need:** Docker (that's it), plus two OpenAI-compatible endpoints on
your network (embeddings + reranker, e.g. TEI / Infinity / vLLM / Ollama). A
chat LLM is only needed for the opt-in extras (HyDE, LLM metadata extraction,
Contextual Retrieval, community reports).

One knob picks the deployment shape: **`ENGRAM_MODE`** (default **`base`**).

```bash
# 1. configuration
cp .env.example .env          # fill in your endpoint URLs

# 2. base mode (the default): the API on the EMBEDDED engramdb store.
#    No database service at all — the store runs in-process, persisted to a
#    named volume, fastest at every scale (ENGRAMDB_QUANTIZATION=b1 makes
#    the vector index ~32× smaller at parity quality).
docker compose up -d --build
```

Want the **graph extras** (Leiden community layer, structured-entity graph)?
Switch the mode and let compose start Neo4j too:

```bash
# in .env:  ENGRAM_MODE=graph  and  COMPOSE_PROFILES=graph
docker compose up -d --build
```

Prefer Postgres? `ENGRAM_MODE=postgres` runs pgvector (graph-lite: sequence and
keyword siblings via SQL, no community layer or entity graph):

```bash
docker compose --profile pgvector up -d postgres
docker compose up -d --build api        # with ENGRAM_MODE=postgres in .env
```

The API is now listening on `localhost:8088`. Endpoints running on the Docker
host itself are reachable from inside the containers as
`http://host.docker.internal:<port>`. Use that instead of `localhost` in
`.env`.

**No server at all — base layer as a library.** The core pipeline + embedded
store import directly (`pip install -e .` — or `-e .[ann]` for the fast ANN
index; layered extras `[neo4j]`, `[postgres]`, `[api]`, `[mcp]`, `[all]` add
the other layers. Equivalent: `pip install -r requirements-core.txt`): no FastAPI, no
database drivers):

```python
import asyncio, httpx
from engram.config import Settings
from engram.core.ingest import ingest_document
from engram.core.search import search
from engram.stores.store import create_store

async def main():
    settings = Settings()                    # ENGRAM_MODE=base → embedded store
    store = create_store(settings)
    await store.connect(); await store.init_schema()
    async with httpx.AsyncClient() as http:  # reaches embeddings + reranker
        await ingest_document(store, http, "the text...", title="notes")
        for hit in await search(store, http, "what did the notes say?"):
            print(hit.rerank_score, hit.text[:80])

asyncio.run(main())
```

Vector indexes, constraints and the fulltext index are created automatically
on startup. `EMBEDDING_DIM` must match your embedding model; changing it
later requires dropping the three `chunk_*_idx` indexes.

### Talk to it

```bash
# feed it a document
curl -X POST localhost:8088/documents \
  -H "Content-Type: application/json" \
  -d '{"text": "<document text>", "title": "My Doc", "source": "wiki"}'

# ask it something
curl -X POST localhost:8088/search \
  -H "Content-Type: application/json" \
  -d '{"query": "how does the ink-drop test work?"}'
```

**Document identity & reference counting.** Each chunk is tied to its document
by a `doc_id` property and a `PART_OF` edge to a `Document` node. That id is
**stable and recomputable**: pass your own `document_id`, or omit it and the id
is the **SHA-256 of the text**. So you can delete a document later without having
stored the id we returned, and re-ingesting the same content is **deduplicated**
(content-addressed) rather than duplicated: an identical re-ingest just
registers its source, skipping re-embedding.

A **`source` is required** on every ingest, and a document can be pulled in by
several sources (contexts), tracked in a `sources` array. Because every document
is reference-counted this way, it can always be cleaned up, so nothing ever sits
unreferenced leaving chunks orphaned. Deletion comes in two flavours:

| Call | Effect |
|---|---|
| `DELETE /documents/{id}?source=S` | drop source `S`'s reference; the nodes are torn down **only when `S` was the last source** |
| `DELETE /documents/{id}` | **hard remove** now, regardless of how many sources reference it |

Either way the teardown is complete: every chunk, its `PART_OF`/`NEXT_CHUNK`/
`HAS_KEYWORD` edges, and any orphaned keywords. `GET /documents` shows each
document's current `sources`.

| Endpoint | What it does |
|---|---|
| `POST /documents` | ingest: chunk → metadata (keywords + summary, no LLM by default) → embed → graph |
| `GET /documents` | list what's in the library |
| `DELETE /documents/{id}` | forget a document: every chunk, its edges, and orphaned keywords |
| `POST /documents` with `supersede_key` | the same, and retire every older document that stated the previous value of that key |
| `POST /documents/{id}/invalidate` | mark a document superseded (non-destructive): default searches stop surfacing it; re-ingest reinstates |
| `POST /search` | the full nine-step pipeline above |
| `POST /search` with `as_of` | the same, over the knowledge as it was at that moment |
| `POST /graph/entities` | load typed domain entity nodes (key + properties) |
| `POST /graph/relations` | load typed relations between entity nodes |
| `POST /communities/rebuild?reports=true` | cluster the corpus into themes + LLM reports (Neo4j+GDS) |
| `GET /communities` | the detected themes with their reports and keywords |
| `POST /communities/search` | rank the themes against a question (global search) |
| `GET /chunks/{id}/context?before=2&after=2` | the surrounding pages of any chunk |
| `POST /feedback` | record which chunks an agent actually used (feeds the opt-in memory boost) |
| `POST /eval` | judge-free retrieval eval of your own golden set against the live store |
| `GET /health` | is everything alive, and which model endpoints does engram call (`model_endpoints`, `plugins`)? |

`POST /search` takes a scope: `tenant_id` and `sources`, each one name or a list, and
a chunk has to match both. Without them (or with `null`) it searches everything. An
**empty list finds nothing**: it stands for a caller that may read no scope.

`POST /search` also accepts a `tuning` object to override search-shaping
settings **per request** (weights, strategies, HyDE, autocut, ...) without a
redeploy, e.g. `{"query": "...", "tuning": {"hyde_enabled": false, "final_top_k": 5}}`.
Only search-shaping fields are accepted; endpoints, credentials and ingest-time
settings are rejected.

Every result is fully transparent. You can see *why* it was chosen:

```json
{
  "chunk_id": "...", "origin": "sibling:sequence:after",
  "channels": ["content", "fulltext"],
  "graph_distance": 1, "graph_proximity": 0.81,
  "retrieval_score": 0.62, "median_score": 0.77,
  "sparse_score": 0.40, "fused_score": 0.71, "rerank_score": 0.94
}
```

(`channels` is the *retrieval* provenance — which channels surfaced the chunk;
the learned-sparse contribution is a re-scoring signal, reported separately as
`sparse_score`.)

The response envelope also carries a **raw retrieval-confidence signal** an agent
can threshold for its own re-query loop (CRAG-style): `top_rerank_score` (the best
hit's absolute relevance — scale depends on the reranker, so compare within one
deployment) and `score_gap` (the normalized margin between the top two hits in
`[0, 1]` — ~1.0 = a clear winner, ~0 = the top hits are indistinguishable;
`null` with fewer than three results, since the margin isn't yet meaningful).
Deliberately raw, not a `high/low` label — an authoritative wrong label is worse
than a number the agent decides on.

### Use it as an agent tool (MCP)

engram is a **retrieval tool**: an agent calls it for the most relevant document
context (with score provenance) and writes the answer itself. Besides the HTTP
API, engram ships a thin **MCP** (Model Context Protocol) adapter so any
MCP-speaking agent can plug it in directly:

```bash
pip install -r requirements-mcp.txt
ENGRAM_API_BASE=http://localhost:8088 python -m engram.mcp_server   # stdio
```

It exposes `search`, `get_chunk_context`, `list_documents`, `search_themes`,
`mark_used`, `add_document` and `invalidate_document` as MCP tools (a thin proxy over the HTTP API above — same store, same
pipeline). engram does not generate answers; it feeds the calling agent perfect
context.

**It also learns from use** (opt-in, `MEMORY_BOOST_ENABLED`). After an agent
answers, it calls `mark_used` (or `POST /feedback`) with the chunk ids it grounded
the answer on; engram stores the (query-embedding → used-chunk) association, and a
later *similar* query injects those chunks into the rerank shortlist — a stateful
signal a stateless retriever can't produce. **Honest scope:** this is an
*operational* capability (cross-session memory, personalization, recurring-query
recall/cost on *your* traffic), **not** a benchmark-quality lever — on standard IR
benchmarks with a strong embedder it shows no measurable nDCG lift, because base
retrieval already finds the relevant chunk (measured in
[bench/RESULTS.md §3](bench/RESULTS.md)). engramdb backend.

### Prove it on your own corpus (`POST /eval`)

Most RAG tools "evaluate" with an LLM grading its own answers — biased,
irreproducible, and silent about *why*. engram scores **retrieval** against a
golden set on *your* data, judge-free:

```bash
curl -s localhost:8088/eval -H 'content-type: application/json' -d '{
  "cases": [
    {"query_id": "q1", "query": "how do I rotate the signing key?",
     "relevant_document_ids": ["doc-42", "doc-77"]}
  ],
  "k_values": [5, 10]
}'
```

You get standard IR metrics (**nDCG@k / Recall@k / P@k / MAP**) each with a
**bootstrap 95% confidence interval** (reproducible — no LLM in the loop), plus
the part nothing else ships: **per-channel attribution**.

```json
{ "metrics": { "nDCG@10": { "mean": 0.74, "ci95": [0.70, 0.78] } },
  "attribution": { "gold_hits_retrieved": 128,
                   "by_channel": { "content": 124, "fulltext": 103, "graph:keyword": 14 },
                   "unique_to_channel": { "fulltext": 9, "content": 5 } } }
```

`unique_to_channel` is the killer line: **9 relevant documents only the fulltext
(BM25) channel found** — exact-term/rare-entity hits the dense vectors missed
entirely, that you'd lose if you dropped it. (And it cuts the other way: if a
channel's unique count is ~0 on your corpus, it's redundant — engram's own
[benchmark findings](bench/RESULTS.md) used exactly this to show the dense
channel carries SciFact while the rest overlap.) Pass `tuning` to A/B a config on
your corpus and *measure* the difference instead of guessing.

### Memory, not just a vector store (`DEDUP_ENABLED`)

An agent's knowledge arrives messily: the same fact gets re-ingested, paraphrased,
across sources and sessions — and some of it later turns out to be wrong. engram's
memory write-path handles both:

- **Near-duplicate handling (opt-in).** A fresh chunk ≥ `DEDUP_COSINE_THRESHOLD`
  cosine-similar to an existing one is **linked** (`near_dup_of`), and search
  **collapses** near-duplicate clusters to their best-retrieved member — except
  when their **numbers disagree**: "$100M" vs "$0M" texts sit inside that cosine
  band but are contradictions, not duplicates, so both sides stay visible (the
  contradiction guard). Non-destructive throughout — the duplicate is still
  stored and linked, never dropped, so a wrong link is recoverable, not a
  deleted fact (the rule dedicated memory systems like Zep/Graphiti follow).
  The threshold is *embedder-coupled* — calibrate it on your own vectors.
- **Supersession.** When an agent learns a stored fact is outdated,
  `POST /documents/{id}/invalidate` (or the MCP `invalidate_document` tool)
  marks the document superseded **without deleting it**: default searches stop
  surfacing it, `tuning {"include_invalidated": true}` reads it back for audit,
  and re-ingesting the same id reinstates it. A fact with a long history does not
  hide its current version: a channel crowded by superseded hits is read deeper.
- **Facts that change (`supersede_key`).** Name the thing a document states the
  current value of, and engram retires the previous statement itself:

  ```bash
  curl -X POST localhost:8088/documents -H "Content-Type: application/json" -d '{
    "text": "Alice works at Initech.", "source": "chat:42",
    "supersede_key": "user:alice/employer"}'
  ```

  Every other valid document with the same key (within the tenant) is marked
  superseded, with `superseded_by` pointing to the new one in `GET /documents`.
  The key decides, not a similarity score: "works at Acme" and "works at Initech"
  are near-identical vectors, and so are two paraphrases that agree. Without a
  `document_id`, the id is a hash of key and text, so every statement keeps its own
  period of validity, even when a value returns ("open", "closed", "open" again).
- **Point-in-time reads (`as_of`).** `{"query": "...", "as_of":
  "2026-03-01T00:00:00Z"}` searches what was stored and valid at that moment.
  This is the time engram *learned* something, not when it became true in the
  world. Re-ingesting a `document_id` of your own replaces its text and date, so its
  earlier version is not kept; for history, use a `supersede_key` without one.

Handy scripts once `.env` is filled in (all run inside the api container):

- `docker compose exec api python -m scripts.demo`: live end-to-end round
  trip (ingest → search with full score breakdown → cleanup) against your
  network services.
- `docker compose run --rm -v "$PWD:/work" api python -m scripts.ingest_file /work/file.md`:
  ingest a file from disk (mounted into the container as `/work`).
- `docker compose exec api python -m scripts.check_db`: connectivity &
  schema check.

---

## Tuning knobs

Everything is a `.env` variable, with sane defaults and zero code changes:

| Knob | Default | What it turns |
|---|---|---|
| `RETRIEVAL_WEIGHT` / `MEDIAN_WEIGHT` / `GRAPH_PROXIMITY_WEIGHT` | 0.55 / 0.30 / 0.15 | the total-score recipe |
| `CONTENT/FULLTEXT_CHANNEL_WEIGHT` | 1.0 / 0.7 | how loud each librarian speaks |
| `SUMMARY/KEYWORDS_CHANNEL_ENABLED` | false / false | embed the summary / the keywords of each chunk too (weights: `SUMMARY/KEYWORDS_CHANNEL_WEIGHT`) |
| `SEQUENCE_MAX_HOPS` | 3 | how many pages before/after to consider |
| `GRAPH_PROXIMITY_MODE` | `decay` | graph-proximity strategy (`decay` per-hop fade is the only built-in; seam for custom plugins) |
| `SEQUENCE_PROXIMITY_DECAY` | 0.7 | per-hop fade in `decay` mode |
| `MMR_LAMBDA` | 0.7 | relevance vs. diversity on the shortlist |
| `AUTOCUT_MIN_GAP` / `AUTOCUT_MIN_KEEP` | 0.25 / 3 | how steep a cliff cuts, floor of kept results |
| `HYDE_ENABLED` / `HYDE_MAX_QUERY_WORDS` | false / 8 | opt-in: imagine the answer first for short queries (adds an LLM hop; unmeasured benefit) |
| `QUERY_INSTRUCTION` / `PASSAGE_INSTRUCTION` | "" / "" | task prefixes for instruction-tuned embedders (E5/GTE/Qwen3); empty = BGE-M3 default |
| `SPARSE_ENABLED` / `SPARSE_WEIGHT` | true / 0.2 | BGE-M3 learned-sparse exact-term re-scoring; engages only when `SPARSE_API_BASE` is set (see below) |
| `DEDUP_ENABLED` / `DEDUP_COSINE_THRESHOLD` | false / 0.95 | memory write-path: link + collapse near-duplicate chunks, contradiction-guarded (see below) |
| `INCLUDE_INVALIDATED` | false | audit reads: surface documents marked superseded via `/invalidate` (tunable per request) |
| `TENANT_OVERFETCH` | 8 | index over-fetch multiple for tenant/scope-filtered reads (ANN returns top-k before the filter) |
| `TOP_K_PER_INDEX` / `SEED_COUNT` | 12 / 8 | channel depth / how many hits get graph-expanded |
| `RERANK_TOP_K` / `FINAL_TOP_K` | 15 / 8 | shortlist size / answer size |
| `METADATA_EXTRACTOR` | `yake` | how per-page keywords + summary are made: `yake` (statistical, no LLM) / `default` (LLM gist, opt-in) / `none` |
| `KEYWORD_LANGUAGE` | `en` | languages of your documents for the statistical keywords, the most common one first (`de`, or `de,en` for a mixed corpus); set it before the first ingest |
| `EXTRACTION_LLM_API_BASE` / `_MODEL` / `_API_KEY` | (blank → `LLM_*`) | point the opt-in LLM extractor at a separate small/fast model, leaving the strong `LLM_MODEL` for HyDE/contextual/community |
| `EXTRACTION_RESPONSE_FORMAT` / `EXTRACTION_EXTRA_BODY` | "" / `{}` | `json_schema` = guaranteed JSON + suppresses thinking (required by LM Studio); `EXTRACTION_EXTRA_BODY` injects per-stack reasoning controls (e.g. `{"reasoning_effort":"none"}`) |
| `EXTRACTION_MAX_TOKENS` / `EXTRACTION_MIN_CHARS` | 0 / 0 | cap extractor output tokens; skip the LLM for chunks shorter than N chars (fall back to yake) |
| `EXTRACTION_CONCURRENCY` | 4 | max parallel LLM calls during ingest (LLM paths only: `METADATA_EXTRACTOR=default` or contextual on) |
| `EMBEDDING_BATCH_SIZE` / `EMBEDDING_CONCURRENCY` | 64 / 4 | texts per embedding request / requests in flight |

---

## Customization

Tuning knobs change *weights*. When you need to change *behaviour* (a different
chunker, a domain-specific extractor, a new fusion rule, or a whole different
graph), engram exposes **pluggable seams** instead of forks. Every seam ships
a default that reproduces the pipeline above, so nothing moves until you opt in.

| Seam | Swap it for | How |
|---|---|---|
| **Chunker** | semantic / markdown / code-aware splitting | register on `CHUNKERS`, set `CHUNK_STRATEGY` |
| **Metadata extractor** | entities, code symbols, Q/A pairs instead of summary+keywords | register on `EXTRACTORS`, set `METADATA_EXTRACTOR` |
| **Channels** | drop/add/re-weight embedded views (e.g. a "title" channel) | `VECTOR_CHANNELS` JSON, or a custom `CHANNEL_SOURCES` entry |
| **Fusion** | RRF, weighted-max, learned combination | register on `FUSIONS`, set `FUSION_STRATEGY` |
| **Expander** | typed-relation / entity-centric graph walks | register on `EXPANDERS`, set `EXPANDER_STRATEGY` |
| **Proximity** | `decay` (built in) or your own | register on `PROXIMITIES`, set `GRAPH_PROXIMITY_MODE` |
| **Router** | auto-pick a preset per query (`heuristic` built in), or off | register on `ROUTERS`, set `ROUTER_STRATEGY` |
| **Reranker** | a different cross-encoder/provider, the cheap `colbert` late-interaction option, or off | register on `RERANKERS`, set `RERANKER_STRATEGY` / `RERANKER_ENABLED` |
| **Graph profile** | project domain entity nodes/relations into the community-detection graph | `GRAPH_PROFILE` JSON |
| **Store backend** | the embedded **engramdb** (default — in-process, fastest, b1 = 32× smaller index), Neo4j, or PostgreSQL + pgvector | `ENGRAM_MODE` (`base`/`graph`/`postgres`), or register on `STORES` + `STORE_BACKEND` |

Two capabilities make *special graphs* (not just documents) first-class:

- **Structured-entity ingest**: `POST /graph/entities` and `POST /graph/relations`
  load typed domain nodes and relations (with label/type sanitization) directly
  into the same Neo4j store, no chunk→LLM→embed detour. Link them to chunks
  (e.g. `(:Chunk)-[:ABOUT]->(:Entity)`) and declare those labels/relations in a
  `GRAPH_PROFILE` so community detection clusters through them.
- **Per-request tuning**: the `tuning` object on `/search` (see above) overlays
  search-shaping settings per call.

Third-party packages can register strategies without touching core by exposing
an `engram.plugins` entry point. A startup **schema guard** (`SCHEMA_GUARD_MODE`)
refuses to serve when the channel set or embedding model no longer match the
indexes already in the store. Full guide: [docs/customization.md](docs/customization.md).

---

## Tests

Tests run in a container too, no local Python needed:

```bash
docker compose run --rm tests
```

This builds the test image, starts Neo4j and Postgres if they aren't already
running, and runs the whole suite. Unit tests cover chunking, all scoring math
(DBSF, MMR, autocut, median-proximity), LLM-output parsing, the store seam and
the full search pipeline with mocked services, including decay proximity,
HyDE blending and autocut behaviour. Two integration tests run ingest + search
against the live Neo4j and the live pgvector store, each skipping itself
automatically when its database is down. Pass pytest args as usual:
`docker compose run --rm tests pytest -k scoring`.

## Benchmarks

**The honest headline: engram matches SOTA retrieval quality, and wins on
performance.** On the production stack (**BGE-M3** + **bge-reranker-v2-m3**, RTX
4080), engram is **statistically tied** with a well-tuned hybrid(dense+BM25)+rerank
baseline *and* the Neo4j backend — bootstrap CIs + paired sign tests, the
difference is within noise. It beats naive single-vector RAG and BM25 clearly. The
**win is performance**: the embedded `engramdb` backend delivers that same quality
as the fastest backend at every scale, **~2× faster multi-hop** than Neo4j running
its former PPR default (since removed project-wide), with a **~32× smaller vector
index** (b1) — in a single in-process library, no server.

Methodology: same datasets / embedder / reranker / metrics across every system, so
the comparison isolates the pipeline, not the models. Full study + every table:
[bench/RESULTS.md](bench/RESULTS.md), [docs/engram-db.md](docs/engram-db.md).

**BEIR SciFact** (5,183 docs · 300 queries) — point estimates; the engram row is
**within noise** of dense+rerank (see below):

| system | nDCG@10 | Recall@10 | MAP |
|---|---|---|---|
| BM25 | 0.652 | 0.774 | 0.613 |
| dense — *naive vector RAG* | 0.642 | 0.775 | 0.599 |
| dense + rerank — *standard 2-stage* | 0.725 | 0.825 | 0.693 |
| hybrid (dense+BM25) + rerank — *strong control* | 0.736 | 0.846 | 0.701 |
| engram | 0.739 | 0.853 | 0.703 |

**Be honest about what that gap is** (rigorous re-run with bootstrap CIs + paired sign
tests + a `hybrid(dense+BM25)+rerank` control — [RESULTS.md](bench/RESULTS.md),
[docs/engram-db.md](docs/engram-db.md)): on **single-hop** BEIR the `engram −
dense+rerank` delta is **not statistically significant** (95%CI straddles 0,
~83% of queries tie) and is **mostly the added BM25 channel** — a plain hybrid
fusion baseline captures almost all of it; engram's distinctive median-proximity /
MMR / graph stages add no *measurable* single-hop nDCG (MMR is a no-op and the
graph is barely exercised when every doc is one chunk). engram's architectural
value shows up where the graph is actually used — **multi-hop** (below) — and in
the operational layer (memory write-path, multi-tenancy, recency), not single-hop
BEIR nDCG.

**Two findings that make the advantage actionable** (full study in
[RESULTS.md §1d–1e](bench/RESULTS.md)):

- **The reranker is the one large, robust quality lever.** Swapping in a 2026
  reranker (Qwen3-Reranker-0.6B — a drop-in, multilingual `CrossEncoder`) lifts
  **every** system by +3–4 nDCG@10, engram included: engram reaches **0.774
  nDCG@10 / 0.891 recall@10**. (Honest note: engram's point estimate over
  `dense+rerank` rises to +2.3, but that gap is **not directionally significant** —
  26 win / 26 loss, sign-p 1.0 — and is a tie vs hybrid+rerank; the *reranker*, not
  the architecture, is what moves quality.) **Ship the reranker with
  [`deploy/reranker`](deploy/reranker)** — it's the highest-leverage knob, and it
  benefits any backend.
- **A stronger *embedder* barely moves the result** (Qwen3-Embedding is +4.4
  dense yet ≈tied at engram's pipeline) — the reranker caps it. So **BGE-M3 stays
  the robust default**; chase the reranker, not the embedder.

On **multi-hop** retrieval (HotpotQA — recall@k of the *linked* supporting
passages, the metric HippoRAG reports), the graph is a **robustness floor, not a
benchmark win** — and we've measured both ends honestly. With a *weak* embedder
(MiniLM) the keyword-graph + PageRank expansion gives a large lift (**+1.7 / +1.9
pts** Recall@5/@10 over dense+rerank, +11 pts over naive dense). But with the
**production stack** (BGE-M3 + bge-reranker-v2-m3, n=500) the strong embedder
*already* retrieves the linked passages (dense+rerank Recall@5 = 0.937), so
engram's graph is **statistically tied** with dense+rerank *and* a hybrid+rerank
control (ΔRecall@5 ≈ 0, paired sign-p > 0.4) — even with PPR on (measured before
its removal). It never costs you, and it helps exactly when the embedder is
weak. Notably, the embedded **engramdb** backend (decay) **matched neo4j's
then-default PPR** here (Recall@5 0.937 vs 0.936) at ~2× the speed — the
measurement that justified removing PageRank in favour of per-hop decay
project-wide: it loses nothing on multi-hop. *(Takeaway: engram's value is robustness + the operational
layer — memory write-path, multi-tenancy, recency, the agent-facing retrieval API
— not a single-number nDCG/recall win over a well-tuned hybrid+rerank on public
benchmarks with SOTA models.)*

```bash
# reproduce on GPU (real stack); drop the gpu override for the CPU floor
docker compose -f bench/docker-compose.yml -f bench/docker-compose.gpu.yml run --rm --build runner python -m bench.compare
docker compose -f bench/docker-compose.yml -f bench/docker-compose.gpu.yml run --rm --build multihop
```

---

## Design principles

- **One store by default, but pluggable.** The default is the embedded
  `engramdb` — graph *and* vectors in-process, nothing to deploy or sync. Need
  the community layer or entity graph? `ENGRAM_MODE=graph` swaps in Neo4j
  behind the same `Store` seam; consolidating on Postgres, `pgvector`
  (graph-lite: vector + fulltext + sequence/keyword siblings; no community
  layer or entity graph).
- **Bring your own models *and* store.** Embeddings, LLM and reranker are plain
  OpenAI-compatible HTTP endpoints; the backing store is `STORE_BACKEND`
  (`neo4j`, `pgvector`, or the embedded `engramdb` — no server). Local, on-prem,
  cloud: your call.
- **Degrade, never break.** LLM down? HyDE (when enabled) skips itself. Sparse
  endpoint missing? The dense pipeline is untouched. Reranker down? Results fall
  back to the fused score. Embedding endpoint down? Search degrades to
  fulltext-only (BM25) on the stored embeddings. The store is the only true hard
  dependency in search.
- **Every score is explainable.** Each result tells you how it entered the
  pool, how far it sits in the graph, and what every pipeline stage thought
  of it.

**Stack:** Python 3.12 · FastAPI · embedded **engramdb** *or* Neo4j 5.26 + GDS 2.13
*or* PostgreSQL + pgvector · httpx · numpy · usearch · BGE-M3 embeddings ·
BGE-reranker-v2-m3. Swap any of them.

---

## License

MIT. See [LICENSE](LICENSE).

---

*Built on ideas from: HyDE (Gao et al.), Distribution-Based Score Fusion,
"An Analysis of Fusion Functions for Hybrid Retrieval" (Bruch et al.),
HippoRAG / Personalized PageRank, Maximal Marginal Relevance (Carbonell &
Goldstein, 1998), and one home-grown idea we're proud of:
**median-proximity scoring**.*

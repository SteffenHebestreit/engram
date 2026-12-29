# Changelog

All notable changes to **engram**. Format loosely follows
[Keep a Changelog](https://keepachangelog.com/); versions are tagged in git.

## [Unreleased]

## [0.14.0] - 2026-12-29

One embedding per chunk instead of three: better results on long documents, for a third
of the embedding calls and vector memory. Existing stores start without a new ingest.

### Changed
- **By default a chunk is embedded once, by its text.** The vectors of its summary and of
  its keywords are off (`SUMMARY_CHANNEL_ENABLED` and `KEYWORDS_CHANNEL_ENABLED`, now
  `false`). On long documents (2,200 questions over Wikipedia articles, meetings and German
  web pages) the search is better without them, nDCG@10 +0.024 [+0.016, +0.031], and on
  none of the four datasets worse; on short documents it was already so. The same holds
  for summaries and keywords written by an LLM (+0.011 [+0.002, +0.021]). Both are still
  made: the word search and the keyword graph use them as before.
- **A store that holds more of these vectors than the settings use is accepted at
  startup.** So a store with the old default opens with the new one. The other direction
  is still refused, because newer chunks lack the vectors.

### Added
- `bench/long_documents.py`, the measurement behind this (bench/RESULTS.md, 1i).

### Upgrade notes
- Nothing to do for the new default. The unused vectors of existing documents stay in the
  store until the document is replaced or deleted.
- To keep three vectors, set `SUMMARY_CHANNEL_ENABLED=true` and
  `KEYWORDS_CHANNEL_ENABLED=true` **before** the first start with this version. After it,
  the store counts as one with a single vector per chunk and refuses to start with three.
- Back to 0.13 or older: set both to `false` there, then the store opens.
- `SUMMARY_CHANNEL_WEIGHT` and `KEYWORDS_CHANNEL_WEIGHT` have no effect while their
  channel is off.

## [0.13.0] - 2026-12-29

A search with an empty scope list finds nothing instead of everything. Read the upgrade
note if a client of yours sends empty lists.

### Changed
- **An empty `tenant_id` or `sources` list in a search finds nothing.** Until now `[]`
  counted as "no filter", so a caller whose list of readable scopes came out empty got
  the documents of all others. Leaving the field out, or sending `null`, still searches
  everything. The search returns before it calls a model.

### Fixed
- The MCP `search` tool dropped an empty `tenant_id` or `sources` (list or string) and
  so searched everything. It passes them on now, and they find nothing.

### Upgrade notes
- A client that sends `[]` (over MCP also `""`) to search everything must leave the
  field out or send `null` instead.
- Custom stores need no change: the search returns before it reaches them.

## [0.12.0] - 2026-12-28

Several languages in one corpus or one document, and a word search on pgvector that
finds things. No upgrade steps: with one language the keywords are the same as in
0.11.0, and the pgvector index does not change.

### Added
- **`KEYWORD_LANGUAGE` takes a list: `de,en`** for a corpus with documents in several
  languages, or several languages in one document. The language of each chunk is
  recognized by its filler words, with the lists YAKE already has; a chunk in two
  languages is taken apart by sentence, and each gets keywords by its share. In 1,400
  German and English passages, 99 % kept exactly the keywords they get with their own
  language alone; before, one of the two languages had filler in 35 to 43 % of its
  keywords. Of 700 chunks half German, half English, 97 % got keywords from both. A
  single language works as before.

### Fixed
- **pgvector: the word search found nothing for most questions.** It required every
  word of the query in one chunk. It now takes any of them, as the other backends do,
  skips the filler words of the query's language (`KEYWORD_LANGUAGE`) and starts with
  the rarest words, so that its time does not grow with the table. Recall@10 of the
  word search alone over 29,000 chunks: German questions 0.03 to 0.77, English 0.24
  to 0.87, SciFact 0.07 to 0.75, for 2 to 15 ms more per query (median). The whole
  search without a reranker gained 0.04 to 0.08 nDCG@10 where question and text share
  a language; with a reranker the gain (0.02 to 0.06) is not significant. Questions in
  the other language are found as before. The index stays as it is, no upgrade step.
- `KEYWORD_LANGUAGE` accepts the ISO codes `cs` (Czech) and `nb` (Norwegian Bokmål);
  only YAKE's own names `cz` and `no` worked.

## [0.11.0] - 2026-12-28

Statistical keywords in the language of the documents. No upgrade steps: without
the new setting, keywords are extracted as in 0.10.0.

### Added
- **`KEYWORD_LANGUAGE`: statistical keywords in the language of the documents**
  (`de`, `fr`, `es`, ...; default `en`, as before). The default extractor treated
  every text as English, so German filler words ("die", "der pumpe") became keywords
  and linked unrelated chunks in the graph: 98 % of the keyword links between 2,876
  German passages (GermanDPR), none with `de`. Ranking did not change measurably
  (nDCG@10 0.863 and 0.868, 400 queries). An unknown code is refused at start. Set
  it before the first ingest: stored documents keep their keywords until they are
  deleted and ingested again. The LLM extractor needs no setting, but uses this one
  where it falls back to statistical keywords.

## [0.10.0] - 2026-12-28

The durability and recall release: the embedded store keeps every acknowledged
write through a crash, searches small scopes exactly and answers faster;
documents can state facts that change (`supersede_key`) and be read as of a
moment (`as_of`). Read the upgrade notes below before you update an engramdb
deployment.

### Added
- **`GET /health` reports where engram sends text.** Besides `status`, it
  lists every configured model endpoint as `model_endpoints`: `role`
  (`embedding`, `sparse_embedding`, `llm`, `extraction_llm`, `reranker`,
  `colbert`), `base_url` and `model`. A blank endpoint is not called and
  is not listed. Base URLs carry no user info, query or fragment, one
  without a host is shown as `invalid url`, and no API key is reported.
  `plugins` counts the installed `engram.plugins` entry points; a plugin may
  call endpoints of its own, which cannot be listed. A client that may only send data to approved hosts can judge
  these before it sends a document or a query
  (`engram/core/endpoints.py`).
- **`supersede_key` on ingest: facts that change.** Names the thing a document
  states the current value of (`"user:alice/employer"`). Every other valid
  document with the same key (per tenant) is marked superseded by the new one, in
  every backend. An exact key decides, not a similarity threshold, which cannot
  tell an update from a paraphrase. `GET /documents` shows `invalidated_at` and
  `superseded_by`. Without a `document_id`, the id of such a document is a hash of
  key and text.
- **`as_of` on search: point-in-time reads.** Searches the documents that were
  stored and valid at a moment, including since-superseded ones. Transaction time
  (when engram learned it). Composes with `tenant_id` and `sources`. Both fields
  return 501 on a custom store without support for them.
- **MCP: `add_document` tool** (with `supersede_key`), `as_of` on `search` and
  `include_invalidated` on `get_chunk_context`, so an agent can write memories
  through MCP as well as read them.
- `ENGRAMDB_FSYNC` (default on) and `ENGRAMDB_ANN_THRESHOLD` (default 20000).
- `bench/channel_depth.py`: compares the vector channels and rerank depths.
  Content-only search measured at least as good as all three channels, for a third
  of the embeddings (`bench/RESULTS.md`, 1h). Defaults are unchanged.

### Changed
- **engramdb: writes are durable when they are acknowledged.** Each one goes to
  `<path>.journal` (checksummed, fsynced) before it is applied, and is folded into
  the snapshot at start and shutdown. Before, the only save was a full dump on
  clean shutdown: a crash lost everything since the start, and a dump that failed
  halfway destroyed the previous one. Snapshots are now replaced atomically.
- **engramdb: vector search is exact up to `ENGRAMDB_ANN_THRESHOLD` chunks.** At
  that size a full scan is faster than maintaining a graph and misses nothing.
  Above it the graph is built in the background while the scan keeps serving;
  new writes are searched exactly until the next build. Before, the whole graph
  was rebuilt inside the first search after every write.
- **engramdb: one process per `ENGRAMDB_PATH`.** A second one (several uvicorn
  workers, two containers on one volume) is refused at start. It used to be
  accepted, and the last to shut down silently overwrote the others' data.
- **engramdb: the schema guard now applies** (`SCHEMA_GUARD_MODE`), as on the other
  backends: starting with another embedding model or dimension than the stored
  vectors is an error instead of wrong results.
- engramdb: re-ingesting a document swaps versions in one step; there is no moment
  at which it is missing.
- **engramdb is faster**: a whole search over SciFact takes 6 ms instead of 13 (model
  calls excluded), the first one after a write 15 ms instead of over 600, BM25 over 20k
  chunks 1.2 ms instead of 36. Vectors are held once instead of twice
  (`docs/engram-db.md`, "Storage core").
- engramdb: i8 hits are rescored exactly (recall@12 0.91 → 0.99), and b1 takes a
  larger shortlist (0.96 → 0.99).
- A vector channel weighted 0 is no longer searched.
- New dependency `threadpoolctl`: keeps numpy from spreading each small matrix
  product over all cores, which in containers is many times slower.
- Per-request `tuning` no longer reads the environment and `.env` again (2.6 ms per
  search).
- BM25 in engramdb normalizes Unicode (NFKC + casefold): decomposed umlauts, as
  PDFs and macOS produce them, and "STRASSE"/"Straße" match.
- An explicit `document_id` that resolves to another tenant's document is rejected
  (422) instead of replacing it.

### Fixed
- **Scoped searches (`tenant_id`, `sources`) lost most of a small scope in a large
  corpus**, on engramdb and Neo4j: the filter ran on a global top-N. For a scope of
  0.5 % of 10,000 chunks, 4 % of the correct hits came back. A scope the index
  leaves short is now scanned exactly, on all three backends.
- **pgvector: every search failed with the `pgvector` package 0.5+**, which returns
  its own vector type instead of numpy arrays. A fresh install picks that version.
- **The MCP server did not start with `mcp` 2.x**, which moved the server class.
  Both 1.x and 2.x work.
- A long history of superseded versions could hide the current one. Channels
  crowded by superseded hits are read deeper; `INVALIDATION_OVERFETCH` is now only
  an optimization.
- Text without sentence ends (tables, logs, code, transcripts) became one chunk of
  any length, of which embedder and reranker read only the start. It is now split
  at lines, then words.
- A reranker that returns fewer scores than texts: the missing ones got 0.0, which
  ranks above every negative logit. They now rank last.
- An embedding endpoint that returns fewer vectors than texts is an error instead of
  shifting vectors onto the wrong chunks.
- Neo4j: chunk lookups by document scanned all chunks (missing index on `doc_id`).
- pgvector: an unscoped search never got more than 40 hits per vector channel, the
  default search depth of its index, however many were asked for.
- Invalidating a document twice moved the end of its validity to the second call.

### Upgrade notes
- engramdb opens snapshots of earlier versions as they are and rewrites them in the
  new format. **There is no way back**: 0.9 and older cannot read the result. Copy
  the file first if you may want to return.
- A backup needs both `<path>` and `<path>.journal`, copied while engram is stopped.
- Neo4j and pgvector add their new columns and indexes at startup.

## [0.9.0] - 2026-07-06

Server-side source scoping: a read-side `sources` filter scopes a search to
documents by their reference-counted source tokens — the document-level sibling
of tenant scope-sets, for sharing one content-addressed corpus across scopes
without stamping tenants at ingest.

### Added
- **Read-side `sources` scope filter (document-level scope-sets).**
  `SearchRequest`/`POST /search` and the MCP `search` tool accept
  `sources: str | list[str] | None` — restrict a search to documents whose
  reference-counted `sources` array intersects the set (e.g.
  `["session:abc", "user:alice"]`). The DOCUMENT-level sibling of tenant
  scope-sets, for callers that share one content-addressed corpus across
  source tokens instead of stamping tenants at ingest (tenant ids namespace
  document ids, which would fork shared documents per scope). Composes with
  `tenant_id` (AND). Resolved once per query to a document-id set
  (`Store.source_document_ids`) and applied by every chunk-surfacing read —
  dense channels, fulltext, the graph-sibling gate, and memory-boost
  candidates — with the same over-fetch treatment as the tenant filter
  (`store_common.scoped_fetch_k`; `tenant_fetch_k` stays as a wrapper). No
  matching documents = an empty result, never a fall-back to an unscoped
  read; `[]` normalizes to no filter (mirrors `tenant_scopes`). Write paths,
  ingest dedup (`nearest_chunks`) and reference counting are untouched —
  cross-scope content dedup stays deliberate. Store reads take the filter as
  an optional `doc_ids` kwarg passed ONLY when active, so pre-`sources`
  Store implementations keep working unscoped and fail loudly (TypeError)
  when a sources-scoped search actually needs them. In-process 0-leak matrix
  in `tests/test_sources_filter.py` (resolver, per-read filters, `[]`
  match-nothing, sibling gate, tenant AND-composition, fail-closed empty).

## [0.8.0] - 2026-07-06

The name-complete release: the Python package is `engram` (matching the
project since the 2026-06-14 rename) and every layer is pip-installable via
extras. HTTP/MCP/compose deployments are unaffected by the break below.

### Changed
- **BREAKING (Python API): the package is now `engram`, not `app`** —
  `git mv app engram`, approved as the packaging-grade name. Entrypoints
  move with it: `uvicorn engram.main:app` (or the canonical
  `engram.interfaces.main:app`, which the Dockerfile uses) and
  `python -m engram.mcp_server`. Compose/HTTP/MCP deployments are
  unaffected (the CMD lives in the image); only direct Python imports and
  hand-written `uvicorn app.main:app` invocations must update. Env vars,
  the `engram.plugins` entry-point group (already so named) and the HTTP
  field contract are untouched.
- **Scope decision: the Qwen3-Reranker-4B benchmark is descoped, not
  deferred.** engram targets home/local setups (≤16 GB consumer GPUs); a
  4B-class reranker/embedder does not usably fit that, so the measurement
  would not change engram's recommendations. **Qwen3-Reranker-0.6B stays
  the measured recommended ceiling** (+3.15/+3.84 nDCG@10, RESULTS §1e).
  bench/PENDING.md carries the decision; its method notes remain for
  big-memory deployments.

### Added
- **`pyproject.toml` — installable per layer.** `pip install -e .` = layer 1
  (core) + the embedded engramdb store, no server frameworks or DB drivers;
  extras compose the rest: `[ann]` (usearch), `[neo4j]`, `[postgres]`,
  `[api]`, `[mcp]`, `[all]`. Docker builds keep using requirements*.txt
  (same pins). Note: the PyPI name "engram" is held by an unrelated
  placeholder, so publishing would need a PEP 541 request — checkout/git
  installs are unaffected.

## [0.7.1] - 2026-07-06

CI-green patch of 0.7.0 — no runtime behavior changes; pin this tag rather
than v0.7.0 (whose CI run was red on test-infra only).

### Fixed
- **CI had been red since 2026-07-05 on two counts, both test-infra:**
  (1) the lint step installs ruff unpinned (`>=0.6`), so ruff's rule
  evolution accumulated 64 findings — all fixed properly (modern annotation
  syntax, explicit `zip(..., strict=False)`, `raise ... from exc` on HTTP
  error-shaping, `Registry` → PEP 695 generics) and ruff is now pinned
  `>=0.15,<0.16`; (2) `tests/test_mine_triples.py` / `tests/test_multi_query.py`
  import `bench/`, which the docker test image doesn't ship — they now
  `pytest.importorskip` the bench module (the suite's optional-dep pattern),
  running in a repo checkout and skipping in the image. Verified via the
  exact CI path (fresh image + live Neo4j/Postgres): 246 passed, and the
  GitHub Actions run on this fix is green.

### Changed
- The default-valid invalidation gate on `GET /chunks/{id}/context` moved
  from the HTTP handler into core (`app/core/search.py::fetch_valid_context`)
  so every interface inherits one implementation — response behavior
  unchanged.

## [0.7.0] - 2026-07-06

The 3-layer architecture release: the codebase now *is* the layering (core /
stores / interfaces), setup is one word (`ENGRAM_MODE`, default =
base-layer-only on the embedded store), and only measured-beneficial
mechanisms keep flags. Includes direct answers to StarlingAI's integration
review: [docs/starlingai-answers-2026-07.md](docs/starlingai-answers-2026-07.md)
(pin recommendation, `/search` field-stability commitment, scope/invalidation
semantics, and the release-hygiene fixes it asked for).

### Removed
- **GDS personalized-PageRank proximity (`graph_proximity_mode="ppr"`,
  `PPR_DAMPING`) is gone.** The project's own benchmarks (HotpotQA saturated +
  MuSiQue non-saturated, docs/engram-db.md) measured PPR at **zero quality lift
  over per-hop decay while costing ~65% of store latency at 20k docs** and
  requiring the GDS plugin — the exact "flags for options that aren't
  beneficial" the architecture review set out to prune. `decay` is now the only
  built-in proximity; `GRAPH_PROXIMITY_MODE` remains as the registry seam for
  custom strategies via `engram.plugins`. The `Store` protocol drops
  `graph_proximity` (it existed only for PPR); `app/graph_ppr.py` is deleted
  (the GDS availability probe moved to `graph_community.py`, which still uses
  it for Leiden). *(Migration: remove `GRAPH_PROXIMITY_MODE=ppr` / `PPR_DAMPING`
  from your env; behavior equals the long-standing default.)*

### Added
- **`ENGRAM_MODE` — the one-word setup knob (3-layer architecture).** A
  deployment states its shape once: `base` (default) runs the full RAG/memory
  pipeline on the **embedded engramdb store** — no database service, no chat
  LLM, only the embeddings + reranker endpoints; `graph` selects Neo4j (adds
  the GDS community layer + structured-entity endpoints); `postgres` selects
  pgvector. `STORE_BACKEND` still pins a backend explicitly and overrides the
  mode (existing `.env` files keep working unchanged). The interface layer is
  chosen by what you start (API, MCP, or plain library imports), not by a
  flag. `requirements-core.txt` is the matching base-layer-only dependency set
  (no FastAPI, no drivers) for library use; README shows the snippet.
- **`INVALIDATION_OVERFETCH` — recall guard for supersession-heavy corpora.** The
  default-valid filter drops chunks of superseded documents *after* the candidate
  pool is built, so a dense cluster of near-identical superseded versions filling
  a channel's `TOP_K_PER_INDEX` could starve the still-valid replacement out of
  the pool entirely (it never got fetched). Set `INVALIDATION_OVERFETCH > 1` to
  over-fetch each channel by that multiple before the prune (the same pattern as
  `TENANT_OVERFETCH`), so enough valid candidates survive. Default `1` = off —
  byte-identical fetch depth, so retrieval/benchmarks are unchanged for the
  common case and supersession stays opt-in; engages only when the store supports
  invalidation and the read isn't an `include_invalidated` audit. Per-request
  tunable. *(Residual: superseded docs can still be picked as graph-expansion
  seeds before the prune — a minor recall-efficiency effect that never surfaces
  invalidated content, since the pool filter still removes them.)*
- **Bench tooling** (measure-first probes; none changed the default pipeline):
  `bench/finetune_reranker.py` + `bench/paired_reranker.py` (B5 per-tenant
  reranker fine-tune pipeline — in-domain gain not significant + cross-domain
  regression, so the default reranker is unchanged; RESULTS §1f),
  `bench/multi_query_probe.py` (B6 multi-query/RAG-Fusion probe — clean wash
  under the reranker, not integrated; RESULTS §1g), and `bench/rerank_eval.py`
  (lean reranker isolation that frees the embedder before loading a big
  reranker, so 4B-class rerankers fit a 16 GB card without thrashing;
  bench/PENDING.md).

### Changed
- **The 3-layer package split.** `app/` is now physically layered:
  `app/core/` (the base RAG/memory logic — store-agnostic, server-free, the
  base-layer-only library surface), `app/stores/` (the `Store` protocol +
  the engramdb/neo4j/pgvector backends), `app/interfaces/` (the FastAPI API
  and the MCP adapter); `app/config.py` stays top-level as the shared
  settings surface. Public entrypoints are unchanged — `uvicorn app.main:app`
  and `python -m app.mcp_server` keep working via thin shims (the Dockerfile
  now uses the canonical `app.interfaces.main:app`) — but **direct module
  imports move**: `app.search` → `app.core.search`, `app.store` →
  `app.stores.store`, `app.graph` → `app.stores.graph`, etc. Plugin
  registries, entry points (`engram.plugins`), env vars and the HTTP/MCP
  APIs are untouched.
- **BREAKING (deploy): the default backend is now the embedded `engramdb`**
  (via `ENGRAM_MODE=base`), and compose no longer starts Neo4j by default —
  `docker compose up -d --build` now boots the API alone, persisting the
  embedded store to the `engram_data` volume (`ENGRAMDB_PATH`, default
  `/data/engramdb.pickle` in the container). *Migration for Neo4j
  deployments:* set `ENGRAM_MODE=graph` (or keep your explicit
  `STORE_BACKEND=neo4j`) **and** `COMPOSE_PROFILES=graph` in `.env` so the
  `neo4j` service (now profile-gated, like `postgres` always was) starts with
  `up`. The api service's Neo4j dependency is now optional
  (`depends_on.required: false` — needs docker compose ≥ 2.20).
- **Evidence-based defaults — only fine-tuning flags survive.**
  - `HYDE_ENABLED` now defaults **false** (was true): no benchmark measured HyDE
    as a lift, every quality head-to-head ran with it off, the related
    query-expansion probe was a clean wash under the reranker (RESULTS §1g), and
    default-on forced an LLM endpoint dependency on the minimal setup. Opt back
    in per deployment (`HYDE_ENABLED=true`) or per request.
  - `SPARSE_ENABLED` now defaults **true** (was false) as an **auto-engage**:
    the measured-beneficial learned-sparse signal (+1.1 nDCG@10 / +1.8 R@10 on
    SciFact at the default rerank depth, neutral-to-slightly-positive on
    NFCorpus, never a regression — RESULTS §1c; the isolated dense-only probe's
    +4.0 lives in candidate expansion the shipped re-scoring deliberately does
    not do) activates as soon as `SPARSE_API_BASE` is configured; with no
    endpoint the dense pipeline is byte-identical, so the flip is a no-op for
    existing deployments without a sparse sidecar.
- **`create_store` no longer requires the Neo4j driver when another backend is
  selected.** All three built-in store modules now import behind a guard (only
  `pgvector` was guarded before), so a minimal install can run
  `STORE_BACKEND=engramdb` without `neo4j`/`psycopg` installed — groundwork for
  the layered packaging (core / store / interface).
- `tenant_scopes` moved to the new core-layer `app/scopes.py` (re-exported from
  `store_common` for backends); the search pipeline no longer imports store-layer
  code.
- **`GET /chunks/{id}/context` now honors the default-valid contract.** The
  context endpoint (and the MCP `get_chunk_context` tool that proxies it)
  previously surfaced neighbours even for a document superseded via `/invalidate`
  — a side door around "default searches stop surfacing it." It now drops
  superseded context (empty `chunks`, since context is intra-document) unless the
  caller passes `include_invalidated=true` or the server default enables it. The
  invalidation lookup is skipped entirely on audit reads (no wasted round trip).
- **MCP `search` returns the full response envelope** — `{results,
  top_rerank_score, score_gap}` instead of a bare `results` list — so an agent
  gets the same retrieval-confidence signal the HTTP API exposes and can threshold
  it to decide whether to trust the top hits or re-query. The tool is a thin proxy
  over `POST /search` and now mirrors its shape 1:1 (it previously stripped the
  response-level confidence fields). The confidence keys are always present (null
  when the server omits them). A consumer that read the result as a bare list must
  now read `.results`.

### Fixed
- **The API reported `version="0.5.0"` since the v0.5.0 tag** (visible in
  `/docs` and `/openapi.json`, and flagged by the StarlingAI integration
  review). The version now lives once in `app/__init__.__version__`
  (`0.7.0-dev` between tags) and the FastAPI app reads it.

## [0.6.0] - 2026-07-05

The agent-memory pivot: engram is now an agent-memory engine (RAG is its read
path), and the write-path capabilities below are the differentiation. Pre-1.0
deliberately — the public quality edge vs tuned competitors is not yet proven
(reranker ceiling); 1.0 waits on that measurement.

### Added
- **Document supersession / invalidation — bi-temporal stage 1 (deterministic).**
  `POST /documents/{id}/invalidate` (and the MCP `invalidate_document` tool) marks
  a document superseded WITHOUT deleting it: the data stays stored for audit, but
  default-valid searches drop its chunks from the candidate pool (one batched
  `invalidated_documents` read per search, covering direct hits, graph siblings
  and memory-boost injections). `include_invalidated: true` (search-tunable)
  restores them for audit reads; a full re-ingest of the same id reinstates the
  document (a new version is a new assertion). This is the agent-memory
  supersession write ("this fact is no longer valid") — the deterministic half
  only. The LLM-driven contradiction detector (auto-invalidation) remains gated
  on a measured supersession precision/recall eval, because a false invalidation
  silently hides a still-valid fact. Custom Store implementations without the new
  methods keep working (the read is duck-typed; they just never filter).
- **Near-dup contradiction guard (memory correctness).** `_collapse_near_dups`
  no longer hides a near-duplicate whose NUMBERS disagree with the kept
  representative: ">=0.95 cosine" catches "$100M" vs "$0M" texts that are
  contradictions, not duplicates, and collapsing them silently buried one side
  of a factual disagreement. The guard (`scoring.numeric_conflict`) is no-LLM —
  a normalized numeric-fingerprint comparison (thousands separators stripped,
  order-free, asymmetric presence counts as disagreement) — and conservative in
  the safe direction: a false positive keeps one extra pool candidate for the
  reranker to order; a false negative would hide a fact. True paraphrase dups
  (same figures, different formatting) still collapse exactly as before.
- **Swarm scope-sets: multi-scope reads over the tenant seam (B3).** A search's
  `tenant_id` now also accepts a LIST of scopes readable together — e.g. an
  agent's private scope plus its swarm's shared scope,
  `["swarm1:alice", "swarm1:shared"]` — on the HTTP API, the MCP `search` tool,
  and every Store read (vector/fulltext/nearest_chunks/memory_candidates), with
  the graph-sibling gate applying the same membership test so siblings cannot
  bypass the scope boundary. Deliberately NOT a policy engine: chunks keep a
  single `tenant_id` stamp on write, and the read filter stays the same
  equality-class check (set membership) that earned the 0%-leakage guarantee;
  which scopes a caller may read is the orchestrator's decision (engram holds no
  auth model, same trust contract as single-tenant reads). A bare string behaves
  exactly as before; `[]` normalizes to unscoped. Guarded by a new in-process
  scope-leakage gate (tests/test_store_contract.py — proves the cross-scope
  sibling leak is reachable and then that the pipeline never surfaces it) plus
  scope-set assertions in the neo4j/pgvector integration isolation suite.
- **Separate fast endpoint for the LLM metadata extractor + cost controls.** The
  opt-in `default` extractor (keywords + one-sentence summary per chunk) is the
  high-volume, low-difficulty LLM call, so it can now target its own small/fast
  model independent of the strong model used for HyDE/contextual/community. New
  settings (`app/config.py`): `EXTRACTION_LLM_API_BASE` / `EXTRACTION_LLM_MODEL` /
  `EXTRACTION_LLM_API_KEY` (base and model fall back to their `LLM_*` counterparts
  when blank; the key falls back **only** when no separate `EXTRACTION_LLM_API_BASE`
  is set, so a distinct extraction host never receives the primary provider's token),
  `EXTRACTION_MAX_TOKENS` (caps the tiny output to bound tail latency at the ingest
  fan-out — the metadata call was previously uncapped, unlike HyDE/contextual), and
  `EXTRACTION_MIN_CHARS` (chunks below the threshold skip the LLM and fall back to
  the statistical `yake` path — titles/headers/list items aren't worth a round
  trip). All defaults blank/0, so existing setups are byte-identical.
  Recommended small model: `Qwen3-1.7B-Instruct-2507` (non-thinking by design),
  served with constrained JSON; see `.env.example`.
- **General serving controls for the extractor (`EXTRACTION_RESPONSE_FORMAT` +
  `EXTRACTION_EXTRA_BODY`).** `EXTRACTION_RESPONSE_FORMAT=json_schema` sends the
  `{keywords,summary}` schema -> guaranteed valid JSON via constrained decoding, and
  it suppresses chain-of-thought on servers that gate reasoning behind free-form
  output (it's also **required by LM Studio**, which rejects `json_object`).
  `EXTRACTION_EXTRA_BODY` (JSON) merges serving-specific reasoning controls at the
  request top level, stack-agnostically: `{"chat_template_kwargs":
  {"enable_thinking":false}}` for vLLM Qwen3, `{"reasoning_effort":"none"}` for
  Ollama/LM Studio. Thinking models (Qwen3, Gemma 4) otherwise waste tokens
  reasoning on this trivial task. Defaults reproduce today's behavior.
- **`bench/live_eval.py` — BEIR nDCG against a LIVE model stack.** Drives engram's
  real HTTP pipeline (not local sentence-transformers) against any OpenAI-compatible
  stack (LM Studio / vLLM / TEI) over an in-process `engramdb` store, so models can
  be picked on real hardware with real metrics — including instruction-tuned
  embedders served correctly. Reuses `compare.py`'s `paired_delta` (bootstrap CI +
  sign test), writes per-query scores (`BENCH_OUT`) and runs a paired test vs a
  prior run (`BENCH_COMPARE_TO`); an optional in-process reranker (`BENCH_LOCAL_RERANKER`)
  measures the reranker leg on a stack whose server can't serve one. First result
  (RESULTS §1d-live): qwen3-embedding-0.6b beats bge-m3 on SciFact content-only by a
  significant +3.4 nDCG@10 (95% CI [+1.2,+5.8], p=0.003) — but raw-dense only;
  consistent with §1d, bge-m3 remains the cross-domain-robust default.
- **`bench/extractor_bench.py` — extraction-model bake-off.** Compares any models
  you can serve, head-to-head over engram's real extraction prompt + parser, on
  throughput / p50-p95 latency / mean completion + reasoning tokens (which expose a
  thinking-mode misconfig) / strict-JSON rate / schema adherence / and judge-free
  faithfulness proxies (summary- and keyword-to-chunk cosine, via a local or served
  embedder), with the no-LLM `yake` path as the baseline row. Each model entry
  carries its own `response_format` / `extra_body` / `prompt_suffix` / `api_key_env`,
  so it's serving-stack-agnostic. See `bench/README.md`.

### Changed
- **Default `METADATA_EXTRACTOR` is now `yake` (was `default`) — ingest is
  LLM-free out of the box.** The previous default made one `/chat/completions`
  call per chunk to write a one-sentence summary + keywords, which was the
  dominant ingest bottleneck (serial per-chunk generation, capped at
  `EXTRACTION_CONCURRENCY`). The new default uses statistical keyword extraction
  (YAKE) + the chunk's lead sentence as the summary: **zero LLM calls at
  ingest**, no chat endpoint required, and the cross-document keyword graph
  (`HAS_KEYWORD` linking + sibling expansion) still builds. The LLM extractor
  remains available as an opt-in upgrade (`METADATA_EXTRACTOR=default`) for a
  sharper abstractive gist — but note there is **no benchmark showing the LLM
  summary beats yake on retrieval quality** (every harness ran the summary
  channel inert, on single-chunk corpora), so it is positioned as opt-in, not a
  measured win. Rationale: the summary feeds one modestly-weighted, largely
  *redundant* dense channel (a lossy restatement of text the content channel
  already embeds) plus a marginal BM25 contribution — it does not touch the
  reranker, median-proximity, or MMR, which run on chunk text / `content_embedding`.
  - *Migration:* the channel **set** is unchanged, so this does **not** trip the
    schema guard. Fresh stores: nothing to do. An existing corpus keeps its old
    LLM-derived summary/keyword vectors until re-ingested; to fully adopt yake,
    re-ingest from a clean store (a plain re-ingest reuses byte-identical chunks'
    stored vectors via `REUSE_UNCHANGED_CHUNKS`). To restore the old behavior,
    set `METADATA_EXTRACTOR=default`.

### Fixed
Correctness hardening from an adversarial self-review of this release's own commits:
- **Superseded content could resurrect on re-ingest.** A content-addressed
  re-ingest of an *invalidated* document took the fast path and returned without
  reinstating it, leaving superseded chunks out of the pool with no way back short
  of a store edit. The fast path now checks `invalidated_documents` first.
- **Extraction endpoint could leak the primary provider's API key.** With a
  separate `EXTRACTION_LLM_API_BASE`, the key no longer inherits `LLM_API_KEY`
  (blank ⇒ no `Authorization` header) — the paid provider's token is never sent to
  a different extraction host.
- **A flaky extraction endpoint aborted the whole ingest.** `extract_metadata` now
  degrades to the statistical `yake` path on an endpoint error or `content: null`
  instead of raising, so one bad chat call can't fail a document.
- **Reused chunks lost their sparse weights when the sparse endpoint was down.**
  The reuse splice is now built unconditionally, preserving stored sparse maps.
- **`score_gap` was a misleading 1.0 for any 2-result response** (min-max is
  trivially 1.0 with two points); it now returns `null` below three results.
- **The near-dup contradiction guard dropped multi-dot/signed numbers**
  (`2.4.1`, `-15`), which could let real contradictions collapse; the numeric
  fingerprint now compares them literally.

## [0.5.0] - 2026-06-27

Positioning correction + the embedded backend's headline features. Honest framing:
engram delivers **parity** retrieval quality (CI/significance-tested vs a tuned
hybrid+rerank baseline) and wins on **performance** — the embedded `engramdb`
backend is fastest at every scale, runs in-process (no server), and offers 32×
vector-memory headroom (b1) — plus an agent-memory/operational layer. No
quality-superiority claims (see the rigorous re-benchmark + adversarial review).

### Added
- **Agent-memory write-path — the learning side of `/feedback` (opt-in,
  `MEMORY_BOOST_ENABLED`).** Until now feedback was only *recorded*; this implements
  the learning: with the query embedding stored, a later query injects chunks that
  were *used* for ≥`min_sim`-similar past queries into the rerank shortlist, so
  retrieval can improve from real usage — a stateful signal stateless RAG can't
  produce. New `Store.memory_candidates`; engramdb-first (neo4j/pgvector return
  `[]`). **Honest measurement** ([bench/memory_eval.py](bench/memory_eval.py),
  RESULTS §3): on standard benchmarks with a strong embedder it shows **no quality
  edge** (warm≈cold, n.s.) — base retrieval already finds the gold chunk, so the
  boost is redundant, and BEIR isn't a recurring-query workload. Ships as an
  **operational** capability (cross-session memory, personalization, recurring-query
  cost), **not** a benchmark-quality differentiator. Off by default; no regression.
- **Engram-DB `b1` binary quantization (32× smaller vectors), quality-verified.**
  `ENGRAMDB_QUANTIZATION=b1` packs each vector to 1 bit/dim and retrieves in two
  stages — a `k`×16 **hamming shortlist** then an **exact-cosine rescore** of that
  shortlist — so ranking stays full-precision. On the real production stack
  (`bge-m3` + `bge-reranker-v2-m3`, SciFact) b1 **ties f32 to 3 decimals**
  (nDCG@10 0.7390 vs 0.7389, identical Recall@10) at 1/32 the vector memory. The
  earlier naive `dtype=b1` path (no rescore) was broken/quality-risky and is
  replaced. Covered by `test_b1_quantization_preserves_ranking`. The deep tier of
  the memory ladder: f16 (½×) / i8 (¼×) / **b1 (1/32×)**, all quality-safe.

### Verified
- **Engram-DB quality parity proven on the real production stack** (not just the
  CPU MiniLM floor): GPU head-to-head with `bge-m3` + `bge-reranker-v2-m3`
  ([bench/compare.py](bench/compare.py), now with bootstrap CIs + paired sign
  tests + a hybrid+rerank control) — engram·engramdb **ties** engram·Neo4j (SciFact
  0.7389 vs 0.7373, NFCorpus 0.3377 vs 0.3378) and **beats pgvector** (SciFact
  0.7232, its BM25 channel underperforms); confirmed on multi-hop (engramdb decay
  ties Neo4j PPR) and with Qwen3-Reranker (0.7738 vs 0.7723). **Honest correction**
  (after an adversarial review): engram's lift over a strong `dense+rerank` /
  `hybrid+rerank` baseline is **not statistically significant** — the median/MMR/
  graph stages add no robust single-hop or multi-hop nDCG with production models;
  the architecture is a robustness floor + operational value, and the reranker is
  the real quality lever. See [docs/engram-db.md](docs/engram-db.md).

## [0.4.0] - 2026-06-27

### Added
- **Engram-DB embedded backend** (`STORE_BACKEND=engramdb`, **experimental**) — a
  purpose-built, single-process retrieval store distilled from the v0.3.0
  evaluation: in-process vector search (usearch ANN, `ENGRAMDB_QUANTIZATION`
  f16/f32/i8/b1), BM25 over text+summary+context (contextual BM25), and a
  **native-adjacency** graph (NEXT_CHUNK + keyword) with decay proximity — **no
  PPR/GDS, no community synthesis, no structured-entity graph, no server**.
  Optional pickle snapshot (`ENGRAMDB_PATH`); supports multi-tenancy, recency,
  sparse, near-dup links and feedback. See [docs/engram-db.md](docs/engram-db.md).
  - **Fastest backend at every measured scale, same quality.** Profiler
    (decay-vs-decay, end-to-end): 8.6 ms @2k / 41.6 ms @20k vs Neo4j+decay
    52 / 67 and pgvector 28 / 131; ingest 10–25× faster. Quality on SciFact +
    NFCorpus matches Neo4j/pgvector (e.g. SciFact nDCG@10 0.736, Recall@100 0.970
    — ties Neo4j, beats pgvector). f16 quantization is lossless for ranking; i8
    keeps top-k identical at ¼ the memory. *(Quality parity re-verified
    post-release on the real `bge-m3` + `bge-reranker-v2-m3` stack — see
    [Unreleased].)*

### Changed
- New optional dependency `usearch` (the engramdb ANN index; other backends
  ignore it, and engramdb falls back to an exact matmul if it is absent).

## [0.3.0] - 2026-06-27

### Added

- **Multi-tenant isolation** (`tenant_id` on ingest + search, opt-in) — the
  biggest adoption gap for SaaS RAG, and security-sensitive: every one of the
  four chunk-surfacing reads filters by tenant (dense `vector_search`, BM25
  `fulltext_search`, ingest-dedup `nearest_chunks` filter in-query; graph
  siblings — which reach another tenant via a shared keyword — are filtered in
  the pipeline). Ingest ids are namespaced per tenant so identical content / a
  reused `document_id` can't collide or let one tenant overwrite another's doc.
  Neo4j over-fetches the ANN top-k before filtering; pgvector raises
  `hnsw.ef_search` in-transaction (both keep the filtered top-k full). Gated by a
  **0%-cross-tenant-leakage** test on both live backends.
- **Contextual Retrieval** (`CONTEXTUAL_RETRIEVAL_ENABLED`, opt-in) — Anthropic's
  technique: at ingest an LLM writes a short document-situating context per chunk,
  prepended before embedding so the content vector encodes document-level identity
  (which entity/section/period it belongs to) instead of just the bare passage.
  A change to the embedding *geometry* — the one layer a reranker can't overwrite —
  and complementary to `NEXT_CHUNK` expansion (doc identity baked in at index time
  vs. neighbour context at read time). Degrades to the bare chunk when the LLM is
  down; part of the schema signature. Wired through the existing `CHANNEL_SOURCES`
  seam. Includes **contextual BM25**: the context is also indexed for fulltext
  (Neo4j: alongside text/summary; pgvector: a separate `context_tsv` generated
  column) so the lexical channel benefits too — Anthropic's larger reported gain —
  additively (empty when off → unchanged behaviour).
- **Recency / temporal decay** (`RECENCY_ENABLED`, opt-in) — the agent-*memory*
  signal: after reranking, blend an exponential recency factor on each candidate's
  document age into the final ordering, so among similarly-relevant results the
  newer ones rank higher (what Mem0/Zep/Letta do and pure-relevance RAG ignores).
  Applied **post-rerank**, so it's an orthogonal signal the cross-encoder can't
  overwrite. No schema/ingest change — reuses document `created_at` via a batched
  read (like the sparse/near-dup reads), so the hot retrieval queries are
  untouched. `RECENCY_WEIGHT` / `RECENCY_HALF_LIFE_DAYS` tune it; `SearchResult`
  gains `recency_score`.

- **Reranker sidecar** (`deploy/reranker`) — serves Qwen3-Reranker in engram's
  reranker wire format, since TEI can't serve its causal-LM format. The measured
  **+3.15 / +3.84 nDCG@10** (SciFact / NFCorpus) reranker upgrade, made
  deployable.
- **Adaptive query routing** (`ROUTER_STRATEGY=heuristic`) — a no-LLM `ROUTERS`
  registry + classifier that auto-selects a preset per query (factoid →
  balanced, complex/thematic → max_quality); an explicit preset always wins.
 
- **Implicit-relevance feedback** (`POST /feedback`, MCP `mark_used`) — an agent
  reports which chunks it grounded its answer on; engram persists the
  (query → used-chunk) positives as the foundation for offline hard-negative
  mining + weight tuning.

### Changed

- **`GRAPH_PROXIMITY_MODE` now defaults to `decay`** (Personalized PageRank is
  opt-in). A full store/graph evaluation showed PPR adds **no measurable quality**
  over trivial per-hop decay on both saturated (HotpotQA) and non-saturated
  (MuSiQue) multi-hop benchmarks, while being the single most expensive,
  fastest-growing store operation (~65% of search latency at 20k docs; ~2.7×
  faster to drop it) and requiring the Neo4j GDS plugin. Set
  `GRAPH_PROXIMITY_MODE=ppr` to opt back in.

### Evaluation & docs

- **Store/graph evaluation** ([docs/engram-db.md](docs/engram-db.md)) — latency
  profiling + scale sweep + PPR decomposition, quality on SciFact, NFCorpus,
  HotpotQA and MuSiQue, and a chunking ablation. Headlines: **pgvector** wins
  below ~5k docs, **Neo4j + decay** above (it scales nearly flat while pgvector
  grows); the graph adds ≤ ~2 pt on multi-hop only, PPR and `NEXT_CHUNK` add ~0 —
  the dense embedder + cross-encoder reranker do the work. This is also the design
  brief for a future purpose-built **Engram-DB** store (native adjacency + decay,
  no PPR).
- **Competitive scorecard** ([docs/competitive-scorecard.md](docs/competitive-scorecard.md))
  vs LangChain/LlamaIndex, RAGFlow, Weaviate, Zep/Mem0.
- **Benchmark harness** extended: `bench/profile_latency.py` (latency breakdown +
  scale sweep), parameterized datasets (`BENCH_DATASET`,
  `BENCH_MULTIHOP_DATASET=musique`), and `bench/chunk_context.py`. Bigger-model
  runs remain queued in [bench/PENDING.md](bench/PENDING.md).

## [0.2.0] - 2026-06-26

### Added
- **Pluggable storage** — a `Store` protocol with **Neo4j** (graph + vector + GDS
  Personalized PageRank) and **PostgreSQL + pgvector** backends (`STORE_BACKEND`).
- **Learned-sparse channel** (BGE-M3 `lexical_weights`), opt-in `SPARSE_ENABLED` —
  an exact-term signal folded into the fused score.
- **ColBERT** late-interaction reranker strategy (`RERANKER_STRATEGY=colbert`).
- **Asymmetric query/passage instruction prefixes** for instruction-tuned
  embedders (E5/GTE/Qwen3): `QUERY_INSTRUCTION` / `PASSAGE_INSTRUCTION`.
- **Judge-free eval harness** — `POST /eval`: IR metrics (nDCG/Recall/P@k/MAP)
  with bootstrap confidence intervals + **per-channel gold-hit attribution**, via
  the new `SearchResult.channels` provenance.
- **Memory write-path (M1)** — `nearest_chunks` primitive + non-destructive
  near-duplicate linking/collapse (`DEDUP_ENABLED`).
- **MCP server** (`app/mcp_server.py`) — `search` / `get_chunk_context` /
  `list_documents` / `search_themes` as MCP tools.
- **Community/theme layer** (Leiden + LLM reports), **search presets**
  (cheap/balanced/max_quality), **observability**, **structured-entity ingest**.
- **Benchmark harness** (`bench/`) with [RESULTS.md](bench/RESULTS.md), and a
  reference **BGE-M3 sidecar** (`deploy/bge-m3`) serving dense + sparse + ColBERT.

### Changed
- Chunk overlap now defaults to **0** — the `NEXT_CHUNK` graph recovers seam
  context, so overlap is redundant (and semantic chunking largely unnecessary).
- Renamed advancedRAG → **engram**; new README + logo.

### Notes
- Controlled benchmarks (same models, only the architecture changes): engram's
  architecture showed a **+1.6 to +2.2 nDCG@10** point estimate over naive
  dense+rerank on SciFact. **⚠️ Superseded — see [Unreleased]:** a later rigorous
  re-run (bootstrap CIs + paired sign tests + a hybrid+rerank control) found this
  delta is **not statistically significant** and is mostly the BM25 channel, not
  the graph/median/MMR. The **reranker is the one highest-leverage, robust lever**;
  upstream signals (sparse, graph, stronger embedder) cap at it. Full study +
  honest negatives in [bench/RESULTS.md](bench/RESULTS.md).

## [0.1.2] - 2026-06-14

### Added
- Fulltext-only fallback when the embedding endpoint is unavailable (search
  degrades to lexical retrieval instead of failing).

## [0.1.1] - 2026-06-14

### Added
- Reranker fallback: degrade to the fused score when the reranker is down.

## [0.1.0] - 2026-06-14

### Added
- Initial release — graph-augmented RAG over Neo4j: HyDE, 4-channel DBSF fusion
  (content / summary / keywords + BM25 fulltext), shared-keyword graph +
  Personalized PageRank proximity, median-proximity scoring, MMR shortlist,
  cross-encoder rerank, and autocut. Docker-only setup; tests in containers.

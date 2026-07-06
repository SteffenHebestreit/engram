# Answers to StarlingAI's open questions (2026-07)

StarlingAI's `docs/engram-reevaluation-2026-07.md` (§8) asked the engram
maintainers eight questions. Answered here, against **v0.7.0** (tagged the day
of this document; **pin `v0.7.1`** — identical runtime behavior plus the
CI-green test-infra fixes). TL;DR: **pin the `v0.7.1` tag** — it contains everything
your phased plan needs (confidence signals, scope-sets, invalidation +
default-valid context gating, `INVALIDATION_OVERFETCH`, the MCP full
envelope), reports its true version, and releases are cut properly from now
on.

## 1. Pin target — tag or HEAD?

**Pin the `v0.7.0` tag.** It supersedes both options you weighed: the three
post-`v0.6.0` capabilities you wanted from HEAD (`INVALIDATION_OVERFETCH`,
MCP full envelope, `/chunks/{id}/context` default-valid gating) are all in
it. Release hygiene is fixed as part of this cut: the API now reports its
real version from a single source (`/openapi.json` said `0.5.0` for two
releases — your finding, now fixed), tags come with GitHub Releases again,
and the CHANGELOG is the authoritative delta record.

Heads-up on `v0.7.0` content relevant to you (full details in the
CHANGELOG):

- **No-ops for your deployment:** the default backend flip to embedded
  engramdb (you already pin `STORE_BACKEND=engramdb` explicitly), HyDE now
  default-off (you run no chat LLM — one less degrade path firing),
  learned-sparse default-on (only engages when `SPARSE_API_BASE` is set —
  yours isn't), GDS PageRank removed (you never used it; a stale `ppr`
  value degrades to decay with a warning, never an error).
- **Internal module paths moved** (3-layer package split: `engram/core/`,
  `engram/stores/`, `engram/interfaces/`) — invisible over HTTP, which is all you
  consume.

## 2. `tuning.final_top_k` vs top-level `top_k`

**Move to the top-level `top_k`.** It is the public request field, it wins
over everything (`final_top_k = top_k or settings.final_top_k` —
`engram/core/search.py`), and it is part of the frozen request surface (§8
below). `tuning.final_top_k` stays supported as a search-tunable — it is not
deprecated — but top-level `top_k` is the recommended, robust spelling for a
client that just wants N results.

## 3. Scope-sets as the trust boundary

**The trust boundary stays with you, by design — and that is a commitment,
not a gap.** engram will not grow an auth model: `tenant_id` scopes are an
*isolation mechanism* (one scope stamp on write; plain set-membership filter
on every chunk-surfacing read — dense channels and fulltext in-scan, graph
siblings and memory-boost injections at the pool gate), not an
*authorization policy*. Which scopes a caller may read is the orchestrator's
decision — yours.

What engram commits to: the 0%-cross-scope-leakage contract is tested
(`tests/test_multitenancy.py` + the in-proc scope-leakage gate +
`tests/test_store_contract.py` parity across all three backends), any
cross-scope leak is treated as a P0 bug, and the membership-filter semantics
are frozen for 0.x. Our recommendation matches your Phase 2 plan: run your
security-grade leak eval against `v0.7.0`; keeping the client post-filter as
permanent defense-in-depth is a legitimate belt-and-braces choice (it is
cheap), but after a passing eval it is genuinely redundant — retiring it is
your risk call, not a correctness requirement.

## 4. `invalidated_at` vs your reference-count soft-delete

**Coexist — they answer different questions, and the interaction is
defined.** Reference counting answers *"does anyone still hold this
document?"* (source membership; refcount 0 ⇒ hard delete). Invalidation
answers *"is this document's content still asserted true?"* (bi-temporal
stage 1; non-destructive; default reads stop surfacing it; audit reads with
`include_invalidated: true` still can). The interactions:

- Invalidating a document with remaining source refs: allowed; refs are
  untouched; the document stops surfacing by default but still *exists*
  (list/existence paths still return it, carrying `invalidated_at`).
- Removing a source from an invalidated document: normal refcount rules; at
  zero refs it hard-deletes like any other document.
- Re-ingesting the same document id: reinstates it (a new version is a new
  assertion) — this is the intended "supersede then replace" flow.

Mapped to the lifecycle you proposed: `active` = default; `invalidated` =
`invalidated_at` set (hidden from default reads, present for audit);
`hard-deleted` = refcount 0. It is stable enough to back a Documents-page
soft-delete UI **if** the UI treats it as "mark outdated" (with an audit
toggle), not as "remove" — removal should keep driving your existing
refcount path.

## 5. Dogfooding `/feedback` + memory-boost

**Yes, if the telemetry costs you ~nothing — with honest expectations.** On
saturated IR benchmarks the boost measured no significant quality lift
(RESULTS §3); we ship it because it is the structurally-stateful signal a
stateless pipeline cannot produce, and *real swarm usage is exactly the
missing evidence*. If you enable it: `mark_used` on chunks an agent actually
consumed, `MEMORY_BOOST_ENABLED=true` per-request or per-deployment, and —
the part we care about — run your golden set through `POST /eval` warm vs
cold (or `bench/memory_eval.py`) and share the delta. If the numbers stay
flat on your workload too, that is a publishable negative result and we will
say so in RESULTS. Keep it off if instrumenting `mark_used` costs real
engineering time; it is not a prerequisite for anything else.

## 6. Is engramdb permanent?

**Yes — it is now the default** (`ENGRAM_MODE=base`, v0.7.0), and it is the
backend engram optimizes first. Neo4j and pgvector remain fully supported
modes (`graph` / `postgres`), so `/graph/entities|relations` and
`/communities/*` are not dead project-wide — but they are **permanently
inert on the engramdb backend** (501/empty by design; the measured graph
wins live in the keyword/sequence adjacency engramdb already has, see
`docs/engram-db.md`). Your call to drop them from your adoption list is
correct for your deployment.

## 7. Opting into yake

**Yes — yake has been engram's default since v0.6.0** (`METADATA_EXTRACTOR`
default `yake`; your compose override is what turns it off). It is LLM-free
at ingest and builds the cross-document keyword graph (HAS_KEYWORD sibling
expansion) plus the summary/keywords channels. Two caveats before flipping
it on: (1) it is effectively a **fresh-store flag** — switching mid-corpus
mixes metadata provenance, so enable it and re-ingest (your source-token
re-ingest path makes this cheap); (2) measure it on *your* corpus with
`POST /eval` before/after rather than trusting our benchmarks — BEIR's
corpus shape is not yours. Ingest cost: statistical extraction only, no
extra network calls.

## 8. Field-name stability + live verification

**Verified against v0.7.0, and now a stated contract.** The `/search`
response envelope is:

```
{ "query": str,
  "results": [ { "chunk_id", "document_id", "text", "summary", "keywords",
                 "origin", "channels", "near_dup_of", "graph_distance",
                 "graph_proximity", "retrieval_score", "median_score",
                 "sparse_score", "fused_score", "rerank_score",
                 "recency_score" } ],
  "top_rerank_score": float | null,
  "score_gap": float | null }
```

(`engram/core/models.py::SearchResult` / `SearchResponse`; the MCP `search`
tool mirrors this 1:1.) **Stability commitment for the 0.x line:** existing
snake_case field names are frozen; changes are additive-only within a minor
version; a rename or removal only happens at a minor bump with a
**Breaking** entry in the CHANGELOG. Your `?? 0` key-mapping is therefore
safe across patch/pin bumps of the same minor — and your Phase 0b smoke test
stays a good canary for minor bumps.

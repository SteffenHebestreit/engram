from functools import lru_cache

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .core.channels import VectorChannel
from .core.keywords import DEFAULT_LANGUAGE, parse_keyword_languages
from .core.profiles import GraphProfile

# ENGRAM_MODE -> the layer-2 store backend it selects (see Settings.engram_mode)
MODE_BACKENDS = {
    "base": "engramdb",   # layer 1 + embedded store: zero external services
    "graph": "neo4j",     # + community layer / structured-entity graph
    "postgres": "pgvector",
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # THE setup knob (the 3-layer architecture's mode switch): picks the
    # layer-2 store so a deployment states its shape in one word.
    #   "base"     (default) — base-layer-only: core RAG/memory logic on the
    #              embedded engramdb store. No database service, no chat LLM;
    #              only the embeddings + reranker endpoints are consulted.
    #              Set ENGRAMDB_PATH for persistence (the compose file does).
    #   "graph"    — Neo4j: adds the GDS community layer and the
    #              structured-entity graph endpoints.
    #   "postgres" — PostgreSQL + pgvector, when Postgres is the infra you run.
    # The interface layer is chosen by what you start (uvicorn engram.main:app,
    # the MCP server, or plain library imports) — not by this flag.
    engram_mode: str = "base"

    # storage backend override: "" (default) = follow engram_mode. Set
    # explicitly ("neo4j" / "pgvector" / "engramdb", or a plugin-registered
    # backend) to pin the store independently of the mode.
    store_backend: str = ""

    @model_validator(mode="after")
    def _resolve_mode(self) -> "Settings":
        mode = self.engram_mode.lower()
        if mode not in MODE_BACKENDS:
            raise ValueError(
                f"unknown ENGRAM_MODE {self.engram_mode!r}; "
                f"valid modes: {sorted(MODE_BACKENDS)}"
            )
        self.engram_mode = mode
        if not self.store_backend:
            self.store_backend = MODE_BACKENDS[mode]
        return self

    # graph database (Neo4j backend)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "engram"

    # PostgreSQL + pgvector backend (used when store_backend == "pgvector")
    postgres_dsn: str = "postgresql://engram:engram@localhost:5432/engram"

    # Engram-DB embedded backend (store_backend == "engramdb"): snapshot path for
    # persistence (a `.journal` and a `.lock` file sit next to it); empty =
    # in-memory only. Single-process: a second process on the same path is refused.
    engramdb_path: str = ""
    # fsync every write, so an acknowledged ingest survives power loss. False
    # leaves flushing to the OS: an app crash still loses nothing, a power cut may
    # lose the last seconds — worth it only for bulk loads on slow disks.
    engramdb_fsync: bool = True
    # chunks up to which vector search is an exact scan (perfect recall, no index
    # to build; ~2 ms at 20k x 1024). Above it an ANN graph is built in the
    # background. A search scoped to fewer chunks than this is always exact.
    engramdb_ann_threshold: int = 20_000
    # vector quantization for the ANN index (used above the threshold): "f16" (½ memory, verified lossless
    # for ranking — the default), "f32" (exact), "i8" (¼ memory; top-k identical,
    # ~1pt deep-recall dip), "b1" (1/32 memory, binary — implemented via a 2-stage
    # hamming-shortlist + exact-cosine rescore, so the final ranking stays
    # full-precision; matches f32 on the real stack). The deep memory moat.
    engramdb_quantization: str = "f16"

    # startup guard when the embedding model/dim or channel set no longer match
    # the indexes already in the store: "error" = refuse to start, "warn" = log
    # and adopt, "off" = silently adopt
    schema_guard_mode: str = "error"

    # root log level (DEBUG surfaces a per-search timing/diagnostics summary)
    log_level: str = "INFO"

    # community synthesis (GraphRAG-style theme layer, neo4j+GDS only): smallest
    # Leiden community kept when building the community layer
    community_min_size: int = 1

    # embedding endpoint (OpenAI-compatible /embeddings)
    embedding_api_base: str = "http://localhost:8080/v1"
    embedding_api_key: str = ""
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 1024

    # asymmetric retrieval instructions for instruction-tuned embedders
    # (E5 / GTE / Qwen3-Embedding / NV-Embed / bge-*-v1.5, ...). These models
    # expect a short task instruction prepended to the QUERY (and sometimes the
    # passage) and measurably lose recall without it — engram embeds both sides
    # identically by default, which is correct for BGE-M3 (the default, needs no
    # instruction) but wrong for those models. Both default to "" = today's exact
    # behavior. Set per your embedder's model card, e.g.
    #   E5:               query="query: "    passage="passage: "
    #   bge-v1.5 (en):    query="Represent this sentence for searching relevant passages: "
    #   Qwen3-Embedding:  query="Instruct: Given a query, retrieve relevant passages\nQuery: "
    # Applied to the dense vector channels only; the BM25/fulltext channel always
    # keeps the raw text. `passage_instruction` changes stored vectors, so it is
    # part of the schema signature (changing it trips the startup guard); the
    # query side is query-time only.
    query_instruction: str = ""
    passage_instruction: str = ""

    # learned-sparse (BGE-M3 lexical) retrieval signal. BGE-M3 already
    # produces a sparse term-weight vector alongside its dense one; engram
    # normally discards it. When enabled, chunk + query sparse weights are
    # fetched from a multi-output endpoint and folded into the fused score as an
    # exact-term signal (measured +1.1 nDCG@10 / +1.8 R@10 at the default
    # rerank depth on SciFact, neutral-positive on NFCorpus — RESULTS §1c). It
    # re-scores the candidate pool, so no sparse index is needed; the dense
    # path is untouched.
    # Endpoint contract: POST {sparse_api_base}/embed_sparse {"input": [texts]}
    # -> {"data": [{"index": i, "lexical_weights": {token: weight}}]}.
    # Default True = auto-engage: the signal only activates when sparse_api_base
    # is configured (empty base -> the sparse calls no-op and the dense pipeline
    # is byte-identical), so the flag is purely a fine-tuning off-switch.
    sparse_enabled: bool = True
    sparse_api_base: str = ""
    sparse_api_key: str = ""
    sparse_model: str = "BAAI/bge-m3"
    # weight of the sparse signal in the fused score (alongside retrieval/median/
    # graph-proximity); only applied when sparse_enabled and weights are present
    sparse_weight: float = 0.2

    # memory write-path: near-duplicate handling (M1). When enabled, ingest links
    # a fresh chunk that is >= dedup_cosine_threshold cosine-similar to an existing
    # chunk in *another* document (the canonical) via `near_dup_of`, and search
    # collapses near-duplicate clusters to their best-scored member so an agent
    # re-ingesting the same knowledge (paraphrased, across sources/sessions) can't
    # flood the candidate pool with redundant chunks. Non-destructive: the
    # duplicate chunk is still stored and linked, never dropped (so a false link
    # is recoverable, not a factual deletion). The threshold is EMBEDDER-COUPLED
    # (BGE-M3 + the passage instruction) — calibrate it on your own vectors;
    # boilerplate/templated text and near-identical-but-different numbers sit high.
    dedup_enabled: bool = False
    dedup_cosine_threshold: float = 0.95
    dedup_candidate_k: int = 5

    # LLM endpoint (OpenAI-compatible /chat/completions), shared by query-time
    # HyDE, the opt-in `default` metadata extractor, Contextual Retrieval and
    # community reports.
    llm_api_base: str = "http://localhost:8000/v1"
    llm_api_key: str = ""
    llm_model: str = "qwen2.5-14b-instruct"
    llm_json_mode: bool = True

    # Optional SEPARATE endpoint/model for the per-chunk metadata extractor
    # (METADATA_EXTRACTOR=default) only. Extraction is the high-volume,
    # low-difficulty LLM call (3-8 keywords + a one-sentence summary as JSON), so
    # it pays to point it at a small fast model (e.g. Qwen3-1.7B-Instruct-2507 —
    # served NON-thinking + constrained JSON) while HyDE/contextual/community keep
    # the stronger `llm_*` model above. Each field falls back to its `llm_*`
    # counterpart when left blank, so leaving these unset reproduces today's
    # behaviour exactly. `extraction_max_tokens` caps the (tiny) output to bound
    # tail latency at the ingest fan-out — the reply is only ever a few dozen
    # tokens, but a small model that fails to stop would otherwise generate until
    # `request_timeout`. 0 = no cap (today's behaviour); 96 is a good value.
    extraction_llm_api_base: str = ""
    extraction_llm_api_key: str = ""
    extraction_llm_model: str = ""
    extraction_max_tokens: int = 0
    # chunks shorter than this skip the LLM extraction call entirely and fall back
    # to statistical keywords + first sentence (titles, headers, list items aren't
    # worth a round trip). 0 disables the gate (every chunk hits the LLM).
    extraction_min_chars: int = 0
    # response_format for the extraction call. "" inherits llm_json_mode (json_object
    # when true, none when false) — today's behavior, the OpenAI standard that
    # vLLM/Ollama/llama.cpp/OpenAI accept. Override per your server:
    #   "json_schema" sends the {keywords,summary} schema => GUARANTEED valid JSON
    #     (constrained decoding) and, on servers that gate reasoning behind free-form
    #     output, it suppresses chain-of-thought. Required by LM Studio (which rejects
    #     json_object). The portable "make a tiny model reliable" choice.
    #   "json_object" forces the OpenAI json_object mode regardless of llm_json_mode.
    #   "text"/"none" sends no response_format (rely on the tolerant parser).
    extraction_response_format: str = ""
    # extra fields merged at the TOP LEVEL of the extraction request body (parsed as
    # JSON from the env var) — for serving-specific reasoning controls that have no
    # standard OpenAI field. Stays GENERAL: set whatever your stack needs, e.g.
    #   vLLM Qwen3:        {"chat_template_kwargs": {"enable_thinking": false}}
    #   Ollama/LM Studio:  {"reasoning_effort": "none"}
    # (There is no nested "extra_body" wire key — these go top-level.) {} = nothing
    # added. Only applied to the extraction call, never HyDE/contextual/community.
    extraction_extra_body: dict = {}

    # reranker endpoint
    reranker_api_base: str = "http://localhost:8081"
    reranker_api_key: str = ""
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_format: str = "tei"  # "tei" or "jina"

    # ColBERT late-interaction reranker (select with reranker_strategy="colbert").
    # Scores the MMR shortlist by MaxSim over BGE-M3 multi-vectors — the same
    # model engram already runs. It is NOT a quality lift over the default
    # cross-encoder (bge-reranker-v2-m3 is generally stronger); its win is being
    # ~100x cheaper, so it's the fast late-interaction option (RAGFlow's headline
    # feature) for latency-sensitive or reranker-on-CPU deployments. Needs a
    # multi-vector endpoint; degrades to the fused score when unavailable.
    # Contract: POST {colbert_api_base}/rerank_colbert {"query", "texts": [...]}
    # -> {"data": [{"index": i, "score": float}]} (or a bare [{"index","score"}]).
    colbert_api_base: str = ""
    colbert_api_key: str = ""
    colbert_model: str = "BAAI/bge-m3"
    # reranker stage: disable to skip the cross-encoder round trip entirely
    # (results then fall back to the fused score, exactly like a reranker-down);
    # reranker_strategy selects a registered reranker (see engram/core/rerank.py)
    reranker_enabled: bool = True
    reranker_strategy: str = "http"

    # HTTP client tuning for the embedding/LLM/reranker calls: per-request
    # timeout (seconds), a shorter timeout for the optional HyDE generation, and
    # the connection-pool ceiling on the shared client
    request_timeout: float = 120.0
    hyde_timeout: float = 30.0
    http_max_connections: int = 64

    # chunking
    # which registered Chunker strategy to use (see engram/core/chunking.py); "fixed"
    # is the built-in paragraph/sentence window splitter
    chunk_strategy: str = "fixed"
    chunk_target_chars: int = 1800
    # chunk overlap defaults to 0: engram retrieves a hit's neighbouring chunks
    # via the NEXT_CHUNK graph (sequence expansion), so the seam context an
    # overlap would duplicate is already recovered — overlap is redundant here
    # (unlike naive RAG, which needs it). Raise it if you run without graph
    # expansion or want a small safety margin.
    chunk_overlap_chars: int = 0

    # which registered MetadataExtractor to use (see engram/core/llm.py). Default is
    # "yake": statistical keyword extraction + the chunk's lead sentence as the
    # summary — NO LLM call at ingest, so ingestion needs no chat endpoint and
    # isn't bottlenecked on per-chunk generation, while the cross-document
    # keyword graph (HAS_KEYWORD linking + sibling expansion) still builds.
    # "default" is the opt-in quality upgrade: an LLM writes a sharper
    # one-sentence summary + keywords per chunk (one /chat/completions call per
    # fresh chunk — the ingest bottleneck it replaced). "none" = no metadata at
    # all (leave the summary/keywords channels off with it).
    # NOTE: this is effectively a FRESH-STORE flag. Switching it mid-corpus mixes
    # provenance in the summary/keywords vector channels (yake lead-sentence vs an
    # LLM gist vs empty embed to different points), so change it before the first
    # ingest or re-ingest the corpus. It is deliberately NOT in the schema
    # signature: the default itself changed (default->yake), so guarding on it
    # would trip every existing store on upgrade even when nothing was switched.
    metadata_extractor: str = "yake"

    # languages of the ingested texts, for the statistical keywords ("yake", also the
    # fallback of "default"): "de", or "de,en" for a mixed corpus, the most common one
    # first. A language missing here has its filler words turned into keywords, which
    # link unrelated chunks. Like the extractor itself it takes effect for newly
    # extracted chunks only. pgvector's word search also uses it, to skip the filler
    # words of a query.
    keyword_language: str = DEFAULT_LANGUAGE

    @field_validator("keyword_language")
    @classmethod
    def _known_keyword_language(cls, value: str) -> str:
        return parse_keyword_languages(value)

    @property
    def keyword_languages(self) -> tuple[str, ...]:
        return tuple(self.keyword_language.split(","))

    # Contextual Retrieval (Anthropic): at ingest, an LLM writes a short
    # document-situating context per chunk, prepended to the chunk before
    # embedding so its vector encodes document-level identity (which entity /
    # section / period it belongs to) instead of just the bare chunk. A geometry
    # change the reranker can't overwrite; complementary to NEXT_CHUNK expansion
    # (doc-level identity baked in at index time vs. neighbour context at read
    # time). Opt-in: costs one extra LLM call per fresh chunk at ingest. Changes
    # the stored content vectors, so it is part of the schema signature.
    contextual_retrieval_enabled: bool = False
    # cap on document chars sent as context per chunk call (bounds cost/payload
    # for very large documents; the chunk itself is always sent in full)
    contextual_max_doc_chars: int = 100_000
    # output cap for the generated context (a short 1-2 sentence situating blurb)
    contextual_max_tokens: int = 160

    # ingestion throughput: parallel LLM metadata calls; embedding requests
    # are split into batches (servers cap per-request batch size) with a
    # bounded number in flight
    extraction_concurrency: int = 4
    embedding_batch_size: int = 64
    embedding_concurrency: int = 4
    # incremental re-ingest: when replacing a document, reuse the stored
    # embeddings + metadata of any chunk whose text is byte-identical to one of
    # the document's existing chunks, so only changed chunks pay for fresh LLM
    # extraction + embedding (identical text => identical metadata/vectors)
    reuse_unchanged_chunks: bool = True

    # bi-temporal stage 1 (default-valid reads): search drops chunks of documents
    # explicitly marked superseded via POST /documents/{id}/invalidate (or the MCP
    # invalidate_document tool) — non-destructively, the data stays stored. Set
    # True (tunable per request) to include invalidated documents for audit reads.
    include_invalidated: bool = False

    # up-front over-fetch for default-valid reads: each channel fetches this
    # multiple of top_k_per_index before superseded hits are dropped. Not needed for
    # correctness — a channel left short is re-read deeper on its own — but in a
    # supersession-heavy corpus it saves that second read. 1 = off (default). Only
    # engages when include_invalidated is False and the store supports invalidation.
    invalidation_overfetch: int = 1

    # multi-tenant retrieval: when a /search (or ingest) supplies a tenant_id,
    # every chunk-surfacing read is filtered to it (0% cross-tenant leakage). The
    # vector indexes return their top-k BEFORE the tenant filter, so a filtered
    # query over-fetches this multiple of k then keeps the tenant's k — raise it
    # if a tenant is a tiny slice of a large shared corpus. Untenanted by default.
    tenant_overfetch: int = 8

    # search tuning
    top_k_per_index: int = 12
    seed_count: int = 8
    keyword_sibling_limit: int = 5
    retrieval_weight: float = 0.55
    median_weight: float = 0.30
    # weight of the graph-proximity indication value (1.0 for direct hits,
    # decaying with edge distance for expanded siblings) in the fused score
    graph_proximity_weight: float = 0.15
    rerank_top_k: int = 15
    final_top_k: int = 8

    # recency / temporal decay (opt-in; the "memory" half of engram). After
    # reranking, blend an exponential recency factor on each candidate's document
    # age into the final ordering, so among similarly-relevant results the newer
    # ones rank higher — what an agent memory needs and pure relevance ranking
    # ignores. Orthogonal to relevance and applied *post-rerank*, so it is not
    # overwritten by the cross-encoder. recency_weight=0 / disabled = no change.
    recency_enabled: bool = False
    recency_weight: float = 0.2
    recency_half_life_days: float = 30.0

    # Agent-memory write-path boost (opt-in): the learning side of /feedback. When
    # an agent marks chunks as *used* for a query (implicit relevance), engram
    # remembers the (query-embedding -> used-chunk) association. On a later query,
    # chunks that were used for *similar past queries* are injected into the
    # candidate pool and boosted (weighted by query-query cosine), so retrieval
    # IMPROVES OVER TIME from real usage — a stateful signal a stateless RAG
    # pipeline structurally cannot produce. Folded into the fused score (pre-rerank)
    # so it lifts recall, not just ordering. Off by default; needs recorded feedback.
    memory_boost_enabled: bool = False
    memory_boost_weight: float = 0.5      # contribution of the memory signal to fused_score
    memory_boost_min_sim: float = 0.6     # only past queries this cosine-similar count
    memory_boost_max_neighbors: int = 20  # cap on past-query neighbours considered

    # MMR shortlist selection: trade relevance (lambda) against redundancy
    # with already-picked candidates (1 - lambda); 1.0 disables the penalty
    mmr_lambda: float = 0.7

    # autocut: drop final results after the first rerank-score cliff
    autocut_enabled: bool = True
    autocut_min_keep: int = 3
    autocut_min_gap: float = 0.25  # of the min-max normalized score range

    # HyDE: for short queries, embed an LLM-written hypothetical answer
    # blended with the query embedding (lexical channel keeps the raw query).
    # Default False: no quality benchmark measured HyDE as a lift (every
    # head-to-head ran with it off, and the related query-expansion probe was a
    # clean wash under the reranker — RESULTS §1g), it costs an LLM round trip
    # per short query, and default-on forces an LLM endpoint dependency the
    # base setup shouldn't need. Opt in per deployment or per request.
    hyde_enabled: bool = False
    hyde_max_query_words: int = 8
    hyde_query_weight: float = 0.5  # share of the original query in the blend

    # default search preset applied when a /search request names none (see
    # engram/core/presets.py): "" = no preset, or "cheap" / "balanced" / "max_quality".
    # A per-request `tuning.preset` and explicit tuning fields override it.
    search_preset: str = ""

    # pipeline strategy selection (see engram/core/pipeline.py); defaults reproduce the
    # original inline pipeline
    fusion_strategy: str = "dbsf_convex"
    expander_strategy: str = "sequence_keyword"

    # adaptive query routing (see engram/core/routing.py): a registered router classifies
    # each query and auto-selects a preset (pipeline shape) so callers — e.g. an
    # agent hitting /search — don't tune every request, and simple queries don't
    # pay for the heavy pipeline. "" = off (use search_preset as before);
    # "heuristic" = the no-LLM built-in classifier. A request that names its own
    # preset/tuning always overrides the router.
    router_strategy: str = ""

    # graph schema profile driving the GDS projection (see engram/core/profiles.py) as
    # JSON; None = the built-in document profile (Chunk/Keyword over
    # NEXT_CHUNK/HAS_KEYWORD). Extend it to project domain entity nodes/
    # relations loaded via the /graph/entities + /graph/relations endpoints
    graph_profile: GraphProfile | None = None

    # graph proximity strategy (see engram/core/pipeline.py PROXIMITIES). "decay" (fixed
    # per-hop fade) is the only built-in: GDS personalized PageRank was REMOVED
    # after benchmarks (HotpotQA + MuSiQue) measured no quality lift over decay
    # at dominant cost (~65% of store latency at 20k docs + the GDS plugin) —
    # see docs/engram-db.md. The flag remains as the registry seam for custom
    # proximity strategies registered via the engram.plugins entry point.
    graph_proximity_mode: str = "decay"

    # per-channel weights when fusing the built-in vector indexes (see
    # engram/core/channels.py); the last two only count when their channel is on
    content_channel_weight: float = 1.0
    summary_channel_weight: float = 0.9
    keywords_channel_weight: float = 0.8
    # one embedding per chunk, of its text. These two add an embedding of its
    # summary / its keywords, each with an index of its own; off since measured at
    # best equal on short and long documents (bench/RESULTS.md, 1h and 1i). Turn
    # them on before the first ingest: a store without these vectors refuses to
    # start with them (schema guard); turning them off is fine at any time.
    # Ignored when vector_channels is set.
    summary_channel_enabled: bool = False
    keywords_channel_enabled: bool = False
    # full override of the vector channel set as JSON (e.g.
    # VECTOR_CHANNELS='[{"name":"content","index":"chunk_content_idx",
    # "embedding_prop":"content_embedding","source":"text","weight":1.0}]');
    # None = use the built-in channels from the settings above
    vector_channels: list[VectorChannel] | None = None
    # weight of the fulltext (BM25-style) channel after max-normalization
    fulltext_channel_weight: float = 0.7

    # graph expansion: sequence neighbours are followed along the directional
    # NEXT_CHUNK chain up to N hops; proximity = decay ** hops, so siblings
    # farther from the seed carry a lower indication value
    sequence_max_hops: int = 3
    sequence_proximity_decay: float = 0.7
    keyword_sibling_base_decay: float = 0.4
    keyword_sibling_shared_bonus: float = 0.1  # per shared keyword, capped at 3

    def tuned(self, overrides: dict) -> "Settings":
        """A copy of these settings with per-request overrides applied.

        Only `SEARCH_TUNABLE_FIELDS` may be overridden; anything else raises so
        a caller cannot retarget an endpoint or change the embedding dimension
        at query time. Values are re-validated/coerced, so JSON ints/strings
        land as the right type.
        """
        if not overrides:
            return self
        bad = set(overrides) - SEARCH_TUNABLE_FIELDS
        if bad:
            raise ValueError(
                f"non-tunable fields: {sorted(bad)}; "
                f"tunable: {sorted(SEARCH_TUNABLE_FIELDS)}"
            )
        # validate the changed fields only: building a new Settings would read the
        # environment and .env again, on every request
        tuned = self.model_copy()
        for name, value in overrides.items():
            self.__pydantic_validator__.validate_assignment(tuned, name, value)
        return tuned


# fields a caller may override per /search request (search-shaping only — never
# endpoints, credentials, embedding dim/model, or ingest-time settings)
SEARCH_TUNABLE_FIELDS: frozenset[str] = frozenset(
    {
        "top_k_per_index",
        "seed_count",
        "keyword_sibling_limit",
        "retrieval_weight",
        "median_weight",
        "graph_proximity_weight",
        "sparse_enabled",
        "sparse_weight",
        "dedup_enabled",
        "include_invalidated",
        "invalidation_overfetch",
        "rerank_top_k",
        "final_top_k",
        "recency_enabled",
        "recency_weight",
        "recency_half_life_days",
        "memory_boost_enabled",
        "memory_boost_weight",
        "memory_boost_min_sim",
        "memory_boost_max_neighbors",
        "reranker_enabled",
        "reranker_strategy",
        "mmr_lambda",
        "autocut_enabled",
        "autocut_min_keep",
        "autocut_min_gap",
        "hyde_enabled",
        "hyde_max_query_words",
        "hyde_query_weight",
        "fusion_strategy",
        "expander_strategy",
        "graph_proximity_mode",
        "content_channel_weight",
        "summary_channel_weight",
        "keywords_channel_weight",
        "fulltext_channel_weight",
        "vector_channels",
        "sequence_max_hops",
        "sequence_proximity_decay",
        "keyword_sibling_base_decay",
        "keyword_sibling_shared_bonus",
    }
)


@lru_cache
def get_settings() -> Settings:
    return Settings()

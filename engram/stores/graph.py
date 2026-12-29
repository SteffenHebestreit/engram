import json
import logging
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase

from ..config import get_settings
from ..core.channels import resolve_vector_channels
from ..core.schema import (
    SCHEMA_MISMATCH_MSG,
    schema_guard_decision,
    schema_signature,
    wider_signatures,
)

# Extracted clusters, re-exported so existing callers and test monkeypatch seams
# (graph.get_chunk_recency, graph.detect_communities, ...) keep resolving
# through this module unchanged:
#   graph_community.py — Leiden detection + Community-node persistence
#                        (+ the GDS availability probe)
#   graph_feedback.py  — memory write-path (feedback / near-dup links / recency)
from .graph_community import (  # noqa: F401 — re-exported names
    COMMUNITY_GRAPH,
    community_vectors,
    detect_communities,
    gds_available,
    list_communities,
    save_communities,
)
from .graph_feedback import (  # noqa: F401 — re-exported names
    get_chunk_recency,
    get_near_dup_links,
    record_feedback,
)
from .store_common import (
    coerce_sparse_weights,
    removal_deleted,
    removal_kept,
    reuse_chunk_record,
    sanitize_fulltext_query,
    sanitize_identifier,
    scoped_fetch_k,
    should_delete_document,
    tenant_fetch_k,
    tenant_scopes,
)

log = logging.getLogger(__name__)

FULLTEXT_INDEX = "chunk_fulltext"

# marker node holding the index schema signature (see engram/core/schema.py)
SCHEMA_META_ID = "schema"


def create_driver() -> AsyncDriver:
    settings = get_settings()
    return AsyncGraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )


async def _read_schema_signature(driver: AsyncDriver) -> str | None:
    async with driver.session() as session:
        result = await session.run(
            "MATCH (m:EngramMeta {id: $id}) RETURN m.signature AS sig",
            id=SCHEMA_META_ID,
        )
        record = await result.single(strict=False)
        return record["sig"] if record else None


async def _write_schema_signature(driver: AsyncDriver, signature: str) -> None:
    async with driver.session() as session:
        await session.run(
            "MERGE (m:EngramMeta {id: $id}) "
            "SET m.signature = $sig, m.updated_at = datetime()",
            id=SCHEMA_META_ID,
            sig=signature,
        )


async def init_schema(driver: AsyncDriver) -> None:
    settings = get_settings()

    # guard: refuse (or warn) if the indexes were built for a different
    # embedding model / dimension / channel set before serving stale results
    current_sig = schema_signature(settings)
    stored_sig = await _read_schema_signature(driver)
    if schema_guard_decision(
        stored_sig, current_sig, settings.schema_guard_mode, wider_signatures(settings)
    ):
        log.warning(SCHEMA_MISMATCH_MSG)

    constraints = [
        "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
        "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
        "CREATE CONSTRAINT keyword_name IF NOT EXISTS FOR (k:Keyword) REQUIRE k.name IS UNIQUE",
    ]
    async with driver.session() as session:
        for stmt in constraints:
            await session.run(stmt)
        # range index for the tenant filter on multi-tenant reads
        await session.run(
            "CREATE INDEX chunk_tenant IF NOT EXISTS FOR (c:Chunk) ON (c.tenant_id)"
        )
        # every per-document read and write looks chunks up by doc_id (ingest,
        # re-ingest, the exact scan of a scoped search); without this each one
        # scanned all chunks
        await session.run(
            "CREATE INDEX chunk_doc_id IF NOT EXISTS FOR (c:Chunk) ON (c.doc_id)"
        )
        await session.run(
            "CREATE INDEX document_supersede_key IF NOT EXISTS "
            "FOR (d:Document) ON (d.supersede_key)"
        )
        for channel in resolve_vector_channels(settings):
            # OPTIONS does not accept query parameters; dim is an int from config
            # and index/prop names come from trusted config, not user input
            await session.run(
                f"""
                CREATE VECTOR INDEX {channel.index} IF NOT EXISTS
                FOR (c:Chunk) ON (c.{channel.embedding_prop})
                OPTIONS {{indexConfig: {{
                    `vector.dimensions`: {int(settings.embedding_dim)},
                    `vector.similarity_function`: 'cosine'
                }}}}
                """
            )
        # Contextual BM25: index the doc-situating context alongside text +
        # summary, so the lexical channel also benefits from Contextual Retrieval.
        # c.context is null for non-contextual chunks, so results are identical
        # when the feature is off (no schema-signature change).
        await session.run(
            f"CREATE FULLTEXT INDEX {FULLTEXT_INDEX} IF NOT EXISTS "
            "FOR (c:Chunk) ON EACH [c.text, c.summary, c.context]"
        )

    # record the signature these indexes were built against (first run adopts;
    # warn/off adopt the new one; error mode already raised above on mismatch)
    await _write_schema_signature(driver, current_sig)


async def save_document(
    driver: AsyncDriver,
    doc_id: str,
    title: str,
    sources: list[str],
    chunks: list[dict[str, Any]],
) -> None:
    """Persist a document with its chunks, embeddings, keywords and relations.

    `sources` is the set of references that pulled this document in (a document
    can be contributed by several sources/contexts); the document's nodes are
    only torn down once every source has been removed (see
    `remove_document_source`).

    Each chunk dict needs: id, seq, text, summary, keywords, and an
    `embeddings` map of {embedding_prop: vector} (one entry per active vector
    channel, e.g. content_embedding/summary_embedding/keywords_embedding). An
    optional `sparse_weights` map of {token: weight} (BGE-M3 learned-sparse) is
    stored as a JSON string when present — Neo4j has no nested-map property type.

    Relations created:
      (Chunk)-[:PART_OF]->(Document)
      (Chunk)-[:NEXT_CHUNK]->(Chunk)      sequential order within the document
      (Chunk)-[:HAS_KEYWORD]->(Keyword)   shared Keyword nodes connect chunks
                                          across the whole graph
    """
    # serialize the optional sparse term-weight map to a JSON string property
    # (a nested map is not a valid Neo4j property value); null clears it
    chunks = [
        {
            **row,
            "sparse_json": json.dumps(row["sparse_weights"])
            if row.get("sparse_weights")
            else None,
        }
        for row in chunks
    ]
    async with driver.session() as session:
        await session.run(
            """
            MERGE (d:Document {id: $doc_id})
            ON CREATE SET d.created_at = datetime()
            SET d.title = $title, d.sources = $sources
            """,
            doc_id=doc_id,
            title=title,
            sources=sources,
        )
        await session.run(
            """
            MATCH (d:Document {id: $doc_id})
            UNWIND $chunks AS row
            MERGE (c:Chunk {id: row.id})
            SET c.doc_id = $doc_id,
                c.seq = row.seq,
                c.text = row.text,
                c.summary = row.summary,
                c.keywords = row.keywords,
                c.sparse_weights = row.sparse_json,
                c.near_dup_of = row.near_dup_of,
                c.tenant_id = row.tenant_id,
                c.context = row.context
            SET c += row.embeddings
            MERGE (c)-[:PART_OF]->(d)
            WITH c, row
            UNWIND row.keywords AS kw
            MERGE (k:Keyword {name: toLower(kw)})
            MERGE (c)-[:HAS_KEYWORD]->(k)
            """,
            doc_id=doc_id,
            chunks=chunks,
        )
        await session.run(
            """
            MATCH (c:Chunk {doc_id: $doc_id})
            WITH c ORDER BY c.seq
            WITH collect(c) AS ordered
            UNWIND range(0, size(ordered) - 2) AS i
            WITH ordered[i] AS a, ordered[i + 1] AS b
            MERGE (a)-[:NEXT_CHUNK]->(b)
            """,
            doc_id=doc_id,
        )


async def delete_document(driver: AsyncDriver, doc_id: str) -> int | None:
    """Delete a document, its chunks and any keywords left orphaned.

    Returns the number of deleted chunks, or None if the document does not exist.
    """
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document {id: $id})
            OPTIONAL MATCH (c:Chunk)-[:PART_OF]->(d)
            WITH d, collect(c) AS chunks
            DETACH DELETE d
            FOREACH (c IN chunks | DETACH DELETE c)
            RETURN size(chunks) AS chunk_count
            """,
            id=doc_id,
        )
        record = await result.single(strict=False)
        if record is None:
            return None
        await session.run("MATCH (k:Keyword) WHERE NOT (k)<-[:HAS_KEYWORD]-() DELETE k")
    return record["chunk_count"]


async def vector_search(
    driver: AsyncDriver,
    index_name: str,
    embedding: list[float],
    k: int,
    tenant_id: str | list[str] | None = None,
    doc_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Query one vector index; returns chunk fields plus the index score [0, 1].

    With `tenant_id` (one scope or a scope set — see store_common.tenant_scopes)
    and/or `doc_ids` (the resolved document-level `sources` filter), restricts to
    those scopes — the ANN returns its top-k before the filter, so over-fetch
    `tenant_overfetch * k` then keep the caller's k. A scope that small in the
    corpus that this still comes back short is scanned exactly instead: otherwise
    most of its matches would be lost, not just reordered."""
    scopes = tenant_scopes(tenant_id)
    fetch_k = scoped_fetch_k(
        k, scopes is not None or doc_ids is not None, get_settings().tenant_overfetch
    )
    async with driver.session() as session:
        result = await session.run(
            """
            CALL db.index.vector.queryNodes($index_name, $fetch_k, $embedding)
            YIELD node, score
            WHERE ($tenants IS NULL OR node.tenant_id IN $tenants)
              AND ($docIds IS NULL OR node.doc_id IN $docIds)
            RETURN node.id AS id, node.doc_id AS doc_id, node.text AS text,
                   node.summary AS summary, node.keywords AS keywords,
                   node.content_embedding AS content_embedding, score
            LIMIT $k
            """,
            index_name=index_name,
            fetch_k=fetch_k,
            embedding=embedding,
            tenants=scopes,
            docIds=doc_ids,
            k=k,
        )
        rows = [dict(record) async for record in result]
        if len(rows) >= k or (scopes is None and doc_ids is None):
            return rows
        return await _exact_scoped_search(
            session, index_name, embedding, k, scopes, doc_ids
        )


async def _exact_scoped_search(
    session: Any,
    index_name: str,
    embedding: list[float],
    k: int,
    scopes: list[str] | None,
    doc_ids: list[str] | None,
) -> list[dict[str, Any]]:
    """Cosine over every chunk in the scope (same [0, 1] score as the index)."""
    result = await session.run(
        "SHOW VECTOR INDEXES YIELD name, properties WHERE name = $index "
        "RETURN properties[0] AS prop",
        index=index_name,
    )
    record = await result.single(strict=False)
    if record is None:
        return []
    # separate predicates, not "$x IS NULL OR ...", so the planner can use the
    # doc_id / tenant_id index
    where = ["c[$prop] IS NOT NULL"]
    if doc_ids is not None:
        where.append("c.doc_id IN $docIds")
    if scopes is not None:
        where.append("c.tenant_id IN $tenants")
    result = await session.run(
        f"""
        MATCH (c:Chunk) WHERE {" AND ".join(where)}
        WITH c, vector.similarity.cosine(c[$prop], $embedding) AS score
        ORDER BY score DESC LIMIT $k
        RETURN c.id AS id, c.doc_id AS doc_id, c.text AS text,
               c.summary AS summary, c.keywords AS keywords,
               c.content_embedding AS content_embedding, score
        """,
        prop=record["prop"],
        docIds=doc_ids,
        tenants=scopes,
        embedding=embedding,
        k=k,
    )
    return [dict(row) async for row in result]


async def nearest_chunks(
    driver: AsyncDriver,
    embedding: list[float],
    k: int,
    min_sim: float,
    exclude_doc_id: str | None = None,
    tenant_id: str | list[str] | None = None,
) -> list[dict[str, Any]]:
    """Content-vector nearest neighbours of `embedding` (memory write-path
    near-duplicate primitive). Reuses the content vector index; ANN returns k,
    then we filter by `min_sim`, optionally exclude one document, and (for
    multi-tenant dedup) restrict to the given scope(s)."""
    settings = get_settings()
    channels = resolve_vector_channels(settings)
    content = next(
        (c for c in channels if c.embedding_prop == "content_embedding"), channels[0]
    )
    scopes = tenant_scopes(tenant_id)
    fetch_k = tenant_fetch_k(k, scopes, settings.tenant_overfetch)
    async with driver.session() as session:
        result = await session.run(
            """
            CALL db.index.vector.queryNodes($index, $fetch_k, $embedding)
            YIELD node, score
            // Neo4j normalizes cosine to (1+cos)/2; convert back to raw cosine
            // so `min_sim` is the same scale as the pgvector backend (1 - dist)
            WITH node, 2.0 * score - 1.0 AS sim
            WHERE sim >= $min_sim
              AND ($exclude IS NULL OR node.doc_id <> $exclude)
              AND ($tenants IS NULL OR node.tenant_id IN $tenants)
            RETURN node.id AS id, node.doc_id AS doc_id, node.seq AS seq,
                   node.text AS text, sim
            ORDER BY sim DESC
            LIMIT $k
            """,
            index=content.index,
            fetch_k=fetch_k,
            embedding=embedding,
            min_sim=min_sim,
            exclude=exclude_doc_id,
            tenants=scopes,
            k=k,
        )
        return [dict(record) async for record in result]


async def fulltext_search(
    driver: AsyncDriver,
    query: str,
    k: int,
    tenant_id: str | list[str] | None = None,
    doc_ids: list[str] | None = None,
) -> list[dict[str, Any]]:
    """BM25-style lexical search over chunk text and summaries.

    Scores are Lucene scores (unbounded); callers must normalize before
    fusing with the [0, 1] vector channel scores. With `tenant_id` (one scope or
    a scope set) and/or `doc_ids`, over-fetch then restrict to those scopes; a
    scope left short of k by that is read again without a fetch limit.
    """
    sanitized = sanitize_fulltext_query(query)
    if not sanitized:
        return []
    scopes = tenant_scopes(tenant_id)
    fetch_k = scoped_fetch_k(
        k, scopes is not None or doc_ids is not None, get_settings().tenant_overfetch
    )
    scoped = scopes is not None or doc_ids is not None

    async def read(session: Any, options: str) -> list[dict[str, Any]]:
        result = await session.run(
            f"""
            CALL db.index.fulltext.queryNodes($index, $q{options})
            YIELD node, score
            WHERE ($tenants IS NULL OR node.tenant_id IN $tenants)
              AND ($docIds IS NULL OR node.doc_id IN $docIds)
            RETURN node.id AS id, node.doc_id AS doc_id, node.text AS text,
                   node.summary AS summary, node.keywords AS keywords,
                   node.content_embedding AS content_embedding, score
            LIMIT $k
            """,
            index=FULLTEXT_INDEX,
            q=sanitized,
            fetch_k=fetch_k,
            tenants=scopes,
            docIds=doc_ids,
            k=k,
        )
        return [dict(record) async for record in result]

    async with driver.session() as session:
        rows = await read(session, ", {limit: $fetch_k}")
        if scoped and len(rows) < k:
            rows = await read(session, "")
        return rows


async def source_document_ids(driver: AsyncDriver, sources: list[str]) -> list[str]:
    """Ids of documents whose reference-counted `sources` array intersects the
    given set — the resolver behind the read-side `sources` filter."""
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document)
            WHERE any(s IN d.sources WHERE s IN $sources)
            RETURN d.id AS id
            """,
            sources=sources,
        )
        return [record["id"] async for record in result]


# Sanitizers are shared via store_common: sanitize_fulltext_query strips Lucene
# syntax from user input; sanitize_identifier whitelists labels/relationship
# types, which cannot be Cypher query parameters, before interpolation.


async def upsert_entities(
    driver: AsyncDriver, label: str, items: list[dict[str, Any]]
) -> int:
    """Upsert typed domain nodes into the graph (structured-entity ingest).

    Each item is `{key, properties?}`; nodes are identified by `label` + `key`.
    Lets a domain graph (e.g. typed entities with their own relations) be
    loaded alongside chunks without the chunk -> LLM -> embed pipeline, so the
    graph profile's projection can spread PageRank through it. Returns the
    number of rows written.
    """
    safe_label = sanitize_identifier(label, "label")
    rows = [
        {"key": str(item["key"]), "properties": item.get("properties") or {}}
        for item in items
    ]
    if not rows:
        return 0
    async with driver.session() as session:
        result = await session.run(
            f"""
            UNWIND $rows AS row
            MERGE (n:`{safe_label}` {{key: row.key}})
            SET n += row.properties, n.updated_at = datetime()
            RETURN count(n) AS n
            """,
            rows=rows,
        )
        record = await result.single()
    return record["n"]


async def upsert_relations(
    driver: AsyncDriver,
    from_label: str,
    rel_type: str,
    to_label: str,
    items: list[dict[str, Any]],
) -> int:
    """Upsert typed relations between existing nodes (structured-entity ingest).

    Each item is `{from_key, to_key, properties?}`; both endpoint nodes must
    already exist (load them with `upsert_entities` first). Returns the number
    of relations written.
    """
    fl = sanitize_identifier(from_label, "from_label")
    tl = sanitize_identifier(to_label, "to_label")
    rt = sanitize_identifier(rel_type, "type")
    rows = [
        {
            "from_key": str(item["from_key"]),
            "to_key": str(item["to_key"]),
            "properties": item.get("properties") or {},
        }
        for item in items
    ]
    if not rows:
        return 0
    async with driver.session() as session:
        result = await session.run(
            f"""
            UNWIND $rows AS row
            MATCH (a:`{fl}` {{key: row.from_key}})
            MATCH (b:`{tl}` {{key: row.to_key}})
            MERGE (a)-[r:`{rt}`]->(b)
            SET r += row.properties, r.updated_at = datetime()
            RETURN count(r) AS n
            """,
            rows=rows,
        )
        record = await result.single()
    return record["n"]


async def document_exists(driver: AsyncDriver, doc_id: str) -> bool:
    """Whether a Document with this id is already in the store."""
    async with driver.session() as session:
        result = await session.run(
            "MATCH (d:Document {id: $id}) RETURN count(d) AS n", id=doc_id
        )
        record = await result.single()
        return record["n"] > 0


async def get_document(driver: AsyncDriver, doc_id: str) -> dict[str, Any] | None:
    """Existing document's sources, chunk count and distinct keywords, or None.

    Lets a content-addressed re-ingest (same text -> same id) skip re-embedding
    identical content and just register the new source.
    """
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document {id: $id})
            OPTIONAL MATCH (c:Chunk)-[:PART_OF]->(d)
            RETURN coalesce(d.sources, []) AS sources, count(c) AS chunk_count,
                   collect(c.keywords) AS keyword_lists,
                   head(collect(c.tenant_id)) AS tenant_id,
                   d.supersede_key AS supersede_key
            """,
            id=doc_id,
        )
        record = await result.single(strict=False)
    if record is None:
        return None
    keywords = sorted(
        {kw.lower() for lst in record["keyword_lists"] if lst for kw in lst}
    )
    return {
        "sources": record["sources"],
        "chunk_count": record["chunk_count"],
        "keywords": keywords,
        "tenant_id": record.get("tenant_id"),
        "supersede_key": record.get("supersede_key"),
    }


async def add_document_source(driver: AsyncDriver, doc_id: str, source: str) -> None:
    """Register another source as a reference to an existing document (no-op if
    already present)."""
    async with driver.session() as session:
        await session.run(
            """
            MATCH (d:Document {id: $id})
            SET d.sources = CASE
                WHEN $source IN coalesce(d.sources, []) THEN d.sources
                ELSE coalesce(d.sources, []) + $source END
            """,
            id=doc_id,
            source=source,
        )


async def remove_document_source(
    driver: AsyncDriver, doc_id: str, source: str
) -> dict[str, Any] | None:
    """Drop one source's reference. When it was the last one, the document's
    chunks, edges and orphaned keywords are deleted; otherwise the document is
    kept with its remaining sources.

    Returns {deleted, remaining_sources, deleted_chunks} or None if no such
    document.
    """
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document {id: $id})
            WITH d, $source IN coalesce(d.sources, []) AS was_present
            SET d.sources = [s IN coalesce(d.sources, []) WHERE s <> $source]
            RETURN d.sources AS sources, was_present
            """,
            id=doc_id,
            source=source,
        )
        record = await result.single(strict=False)
    if record is None:
        return None
    # the atomic Cypher above already computed (remaining, was_present); the
    # keep-or-delete decision is the shared reference-counting rule
    remaining = record["sources"]
    if not should_delete_document(remaining, record["was_present"]):
        return removal_kept(remaining)
    deleted_chunks = await delete_document(driver, doc_id)
    return removal_deleted(deleted_chunks)


async def invalidate_document(driver: AsyncDriver, doc_id: str) -> bool:
    """Mark a document superseded (bi-temporal stage 1) — non-destructive; the
    node and its chunks stay stored, default-valid reads drop them. A full
    re-ingest (delete + save) creates a fresh node and so reinstates."""
    async with driver.session() as session:
        result = await session.run(
            "MATCH (d:Document {id: $id}) "
            "SET d.invalidated_at = coalesce(d.invalidated_at, datetime()) "
            "RETURN d.id AS id",
            id=doc_id,
        )
        return await result.single(strict=False) is not None


async def invalidated_documents(
    driver: AsyncDriver, doc_ids: list[str]
) -> set[str]:
    if not doc_ids:
        return set()
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document)
            WHERE d.id IN $ids AND d.invalidated_at IS NOT NULL
            RETURN d.id AS id
            """,
            ids=doc_ids,
        )
        return {record["id"] async for record in result}


async def documents_with_key(driver: AsyncDriver, key: str) -> list[str]:
    async with driver.session() as session:
        result = await session.run(
            "MATCH (d:Document {supersede_key: $key}) WHERE d.invalidated_at IS NULL "
            "RETURN d.id AS id ORDER BY id",
            key=key,
        )
        return [record["id"] async for record in result]


async def supersede_documents(
    driver: AsyncDriver, doc_id: str, key: str
) -> list[str]:
    """Make `doc_id` the current holder of `key` and close the validity interval of
    every other valid holder where this one's opens (see Store)."""
    async with driver.session() as session:
        result = await session.run(
            """
            // one at a time (until commit): two concurrent uploads would not see
            // each other's key and both stay valid
            MERGE (lock:EngramMeta {id: $lock})
            SET lock.superseded_at = datetime()
            WITH lock
            MATCH (new:Document {id: $id})
            SET new.supersede_key = $key
            WITH new
            MATCH (old:Document {supersede_key: $key})
            WHERE old.id <> $id AND old.invalidated_at IS NULL
            SET old.invalidated_at = CASE
                    WHEN new.created_at >= old.created_at THEN new.created_at
                    ELSE datetime() END,
                old.superseded_by = $id
            RETURN old.id AS id
            """,
            id=doc_id,
            key=key,
            lock=SCHEMA_META_ID,
        )
        return sorted([record["id"] async for record in result])


async def documents_valid_at(driver: AsyncDriver, timestamp: float) -> list[str]:
    # whole microseconds: truncating the float's fraction would land just before
    # the instant it names (.506 -> .505999999)
    seconds, micros = divmod(round(timestamp * 1_000_000), 1_000_000)
    async with driver.session() as session:
        result = await session.run(
            """
            WITH datetime({epochSeconds: $seconds, nanosecond: $nanos}) AS at
            MATCH (d:Document)
            WHERE d.created_at <= at
              AND (d.invalidated_at IS NULL OR d.invalidated_at > at)
            RETURN d.id AS id
            """,
            seconds=seconds,
            nanos=micros * 1000,
        )
        return [record["id"] async for record in result]


async def list_documents(driver: AsyncDriver) -> list[dict[str, Any]]:
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (d:Document)
            OPTIONAL MATCH (c:Chunk)-[:PART_OF]->(d)
            WITH d, count(c) AS chunk_count
            RETURN d.id AS id, d.title AS title,
                   coalesce(d.sources, []) AS sources,
                   toString(d.created_at) AS created_at, chunk_count,
                   toString(d.invalidated_at) AS invalidated_at,
                   d.superseded_by AS superseded_by
            ORDER BY d.created_at DESC
            """
        )
        return [dict(record) async for record in result]


async def fetch_document_chunks(
    driver: AsyncDriver, doc_id: str, embedding_props: list[str]
) -> list[dict[str, Any]]:
    """Existing chunks of a document with their text, metadata and the named
    embedding vectors, for incremental re-ingest (reuse unchanged chunks)."""
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (c:Chunk {doc_id: $id})
            RETURN c.text AS text, c.summary AS summary,
                   c.keywords AS keywords, properties(c) AS props
            """,
            id=doc_id,
        )
        out = []
        async for record in result:
            props = record["props"]
            out.append(reuse_chunk_record(
                text=record["text"],
                summary=record["summary"],
                keywords=record["keywords"],
                context=props.get("context"),
                embedding_props=embedding_props,
                embeddings=props,
                sparse_weights=props.get("sparse_weights"),
            ))
        return out


async def get_sparse_weights(
    driver: AsyncDriver, chunk_ids: list[str]
) -> dict[str, dict[str, float]]:
    """Stored BGE-M3 learned-sparse term-weight maps for the given chunks.

    Returns `{chunk_id: {token: weight}}`, omitting chunks ingested without
    sparse weights. Read once per search over the assembled candidate pool, so
    the sparse signal needs no separate index and no change to the hot read
    queries (vector/fulltext/sibling).
    """
    if not chunk_ids:
        return {}
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (c:Chunk)
            WHERE c.id IN $ids AND c.sparse_weights IS NOT NULL
            RETURN c.id AS id, c.sparse_weights AS sparse
            """,
            ids=chunk_ids,
        )
        out: dict[str, dict[str, float]] = {}
        async for record in result:
            parsed = coerce_sparse_weights(record["sparse"])
            if parsed:
                out[record["id"]] = parsed
        return out


async def fetch_siblings(
    driver: AsyncDriver,
    chunk_ids: list[str],
    keyword_sibling_limit: int,
    sequence_max_hops: int,
) -> list[dict[str, Any]]:
    """Graph expansion around seed chunks.

    Sequence neighbours are walked along the directional NEXT_CHUNK chain up
    to `sequence_max_hops` in both directions; `distance` is the hop count and
    `direction` says whether the sibling comes 'before' or 'after' the seed in
    the document. Keyword siblings (chunks sharing keywords, strongest first)
    always have distance 1 and direction 'lateral'; `strength` is the number
    of shared keywords (1.0 for sequence siblings). Seeds themselves are
    excluded.
    """
    # variable-length bounds cannot be query parameters; hops is an int from config
    hops = max(1, int(sequence_max_hops))
    async with driver.session() as session:
        result = await session.run(
            f"""
            MATCH (seed:Chunk) WHERE seed.id IN $ids
            CALL (seed) {{
                MATCH p = (seed)-[:NEXT_CHUNK*1..{hops}]->(sib:Chunk)
                WHERE NOT sib.id IN $ids
                RETURN sib, 'sequence' AS via, 'after' AS direction,
                       length(p) AS distance, 1.0 AS strength
                UNION
                MATCH p = (sib:Chunk)-[:NEXT_CHUNK*1..{hops}]->(seed)
                WHERE NOT sib.id IN $ids
                RETURN sib, 'sequence' AS via, 'before' AS direction,
                       length(p) AS distance, 1.0 AS strength
                UNION
                MATCH (seed)-[:HAS_KEYWORD]->(k:Keyword)<-[:HAS_KEYWORD]-(sib:Chunk)
                WHERE NOT sib.id IN $ids
                WITH sib, count(k) AS shared
                ORDER BY shared DESC
                LIMIT $kw_limit
                RETURN sib, 'keyword' AS via, 'lateral' AS direction,
                       1 AS distance, toFloat(shared) AS strength
            }}
            RETURN seed.id AS seed_id, sib.id AS id, sib.doc_id AS doc_id,
                   sib.text AS text, sib.summary AS summary,
                   sib.keywords AS keywords, sib.tenant_id AS tenant_id,
                   sib.content_embedding AS content_embedding,
                   via, direction, distance, strength
            """,
            ids=chunk_ids,
            kw_limit=keyword_sibling_limit,
        )
        return [dict(record) async for record in result]


async def fetch_context(
    driver: AsyncDriver, chunk_id: str, before: int, after: int
) -> list[dict[str, Any]] | None:
    """Sequence window around one chunk via the directional NEXT_CHUNK chain.

    Returns the chunk itself (offset 0) plus up to `before` predecessors
    (negative offsets) and `after` successors (positive offsets) in document
    order, or None if the chunk does not exist.
    """
    branches = ["RETURN c AS n, 0 AS offset"]
    if before > 0:
        branches.append(
            f"MATCH p = (n:Chunk)-[:NEXT_CHUNK*1..{int(before)}]->(c)\n"
            "                RETURN n, -length(p) AS offset"
        )
    if after > 0:
        branches.append(
            f"MATCH p = (c)-[:NEXT_CHUNK*1..{int(after)}]->(n:Chunk)\n"
            "                RETURN n, length(p) AS offset"
        )
    subquery = "\n                UNION\n                ".join(branches)
    async with driver.session() as session:
        result = await session.run(
            f"""
            MATCH (c:Chunk {{id: $id}})
            CALL (c) {{
                {subquery}
            }}
            RETURN n.id AS id, n.doc_id AS doc_id, n.seq AS seq,
                   n.text AS text, n.summary AS summary,
                   n.keywords AS keywords, offset
            ORDER BY offset
            """,
            id=chunk_id,
        )
        rows = [dict(record) async for record in result]
        return rows or None

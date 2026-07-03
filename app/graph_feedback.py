"""Neo4j memory write-path reads/writes: feedback, near-dup links, recency.

The agent-memory half of the neo4j Store — the signals engram accumulates from
real usage rather than from ingestion:

- `record_feedback`: implicit-relevance events (`(:Feedback)-[:USED]->(:Chunk)`),
  the positives an offline job can mine for hard negatives / reranker tuning.
- `get_near_dup_links`: the non-destructive near-duplicate links written by the
  dedup write-path, read once per search to collapse duplicate clusters.
- `get_chunk_recency`: document age per chunk, read once per search to blend the
  opt-in recency factor into the final ordering.

Split out of the neo4j Store module (graph.py), which re-exports these names —
this cluster is expected to grow under the agent-memory roadmap (scopes,
bi-temporal validity, consolidation), so it gets its own seam now.
"""

from __future__ import annotations

from neo4j import AsyncDriver


async def record_feedback(
    driver: AsyncDriver,
    query: str,
    used_chunk_ids: list[str],
    query_id: str | None = None,
) -> int:
    """Persist implicit-relevance feedback: a Feedback event linked to the chunks
    an agent grounded its answer on (`(:Feedback)-[:USED]->(:Chunk)`). The
    positives an offline job mines for hard negatives + weight tuning."""
    if not used_chunk_ids:
        return 0
    async with driver.session() as session:
        result = await session.run(
            """
            CREATE (f:Feedback {query: $query, query_id: $query_id,
                                created_at: datetime()})
            WITH f
            UNWIND $ids AS cid
            MATCH (c:Chunk {id: cid})
            MERGE (f)-[:USED]->(c)
            RETURN count(c) AS n
            """,
            # pass params as a dict: session.run()'s first positional is named
            # `query` (the Cypher string), so a `query=` kwarg would collide
            {"query": query, "query_id": query_id, "ids": used_chunk_ids},
        )
        record = await result.single()
        return record["n"]


async def get_near_dup_links(
    driver: AsyncDriver, chunk_ids: list[str]
) -> dict[str, str]:
    """`{chunk_id: canonical_chunk_id}` for chunks linked as near-duplicates
    (memory write-path). Read once per search over the candidate pool to collapse
    near-duplicate clusters; chunks without a link are omitted."""
    if not chunk_ids:
        return {}
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (c:Chunk)
            WHERE c.id IN $ids AND c.near_dup_of IS NOT NULL
            RETURN c.id AS id, c.near_dup_of AS canonical
            """,
            ids=chunk_ids,
        )
        return {record["id"]: record["canonical"] async for record in result}


async def get_chunk_recency(
    driver: AsyncDriver, chunk_ids: list[str]
) -> dict[str, float]:
    """`{chunk_id: age_seconds}` — how old each chunk's document is, by the DB
    clock. Read once per search over the candidate pool to blend a recency factor
    into the final ordering; no new index, no change to the hot read queries."""
    if not chunk_ids:
        return {}
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (c:Chunk)-[:PART_OF]->(d:Document)
            WHERE c.id IN $ids AND d.created_at IS NOT NULL
            RETURN c.id AS id,
                   datetime().epochSeconds - d.created_at.epochSeconds AS age
            """,
            ids=chunk_ids,
        )
        return {record["id"]: float(record["age"]) async for record in result}

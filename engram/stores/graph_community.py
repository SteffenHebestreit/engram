"""Neo4j community layer: Leiden detection over GDS + Community-node persistence.

The GraphRAG-style theme layer (a Neo4j + GDS capability): `detect_communities`
streams Leiden over a fresh projection of the chunk/keyword graph, and the save/
list/vectors functions persist and serve the resulting `Community` nodes with
their LLM reports and report embeddings. Orchestration (report generation, global
search) lives in engram/core/community.py; this module is only the neo4j-specific storage
half, reached through the Store protocol.

Degrades softly: no GDS plugin, no Leiden, or a raced projection all return
None/[] so the caller treats communities as an unsupported capability.

Split out of the neo4j Store module (graph.py), which re-exports these names so
existing `graph.detect_communities(...)` callers keep working unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

from neo4j import AsyncDriver

from ..config import get_settings
from ..core.profiles import resolve_profile

log = logging.getLogger(__name__)

# in-memory GDS projection used for Leiden community detection
COMMUNITY_GRAPH = "engram_community"

# None = not yet probed; probed once per process, since the plugin set only
# changes with a database restart
_gds_available: bool | None = None


async def gds_available(driver: AsyncDriver) -> bool:
    """Whether the Graph Data Science plugin is installed (probed once)."""
    global _gds_available
    if _gds_available is None:
        try:
            async with driver.session() as session:
                result = await session.run("RETURN gds.version() AS v")
                await result.single()
            _gds_available = True
        except Exception:
            _gds_available = False
    return _gds_available


async def detect_communities(
    driver: AsyncDriver, min_size: int = 1
) -> list[dict[str, Any]] | None:
    """Leiden community detection over the projected chunk/keyword graph.

    Returns one entry per community — `{id, chunk_ids, summaries, keyword_lists}`
    (ordered largest first) — or None when GDS/Leiden is unavailable, so the
    caller can treat communities as an unsupported capability and degrade.
    """
    if not await gds_available(driver):
        return None
    labels, rel_config = resolve_profile(get_settings()).projection_spec()
    try:
        async with driver.session() as session:
            result = await session.run("MATCH (c:Chunk) RETURN count(c) AS n")
            if (await result.single())["n"] == 0:
                return []
            # fresh projection (drop is a no-op when absent)
            await session.run(
                "CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName",
                g=COMMUNITY_GRAPH,
            )
            await session.run(
                "CALL gds.graph.project($g, $labels, $rel)",
                g=COMMUNITY_GRAPH,
                labels=labels,
                rel=rel_config,
            )
            result = await session.run(
                """
                CALL gds.leiden.stream($g, {}) YIELD nodeId, communityId
                WITH gds.util.asNode(nodeId) AS n, communityId
                WHERE n:Chunk
                WITH communityId AS id, collect(n) AS chunks
                WHERE size(chunks) >= $min_size
                RETURN id,
                       [c IN chunks | c.id] AS chunk_ids,
                       [c IN chunks | c.summary] AS summaries,
                       [c IN chunks | c.keywords] AS keyword_lists
                ORDER BY size(chunk_ids) DESC
                """,
                g=COMMUNITY_GRAPH,
                min_size=int(min_size),
            )
            rows = [dict(record) async for record in result]
            await session.run(
                "CALL gds.graph.drop($g, false) YIELD graphName RETURN graphName",
                g=COMMUNITY_GRAPH,
            )
        return rows
    except Exception:
        # GDS present but Leiden missing/misconfigured, projection raced, ...:
        # treat as "no community support" rather than failing
        log.warning("community detection failed; treating as unavailable")
        return None


async def save_communities(
    driver: AsyncDriver, communities: list[dict[str, Any]]
) -> int:
    """Replace the community layer: drop existing Community nodes, then write the
    given communities and link their member chunks via IN_COMMUNITY."""
    async with driver.session() as session:
        await session.run("MATCH (comm:Community) DETACH DELETE comm")
        for comm in communities:
            await session.run(
                """
                CREATE (comm:Community {id: $id})
                SET comm.title = $title, comm.summary = $summary,
                    comm.keywords = $keywords, comm.member_count = $member_count,
                    comm.report_embedding = $report_embedding,
                    comm.updated_at = datetime()
                WITH comm
                UNWIND $chunk_ids AS cid
                MATCH (ch:Chunk {id: cid})
                MERGE (ch)-[:IN_COMMUNITY]->(comm)
                """,
                id=str(comm["id"]),
                title=comm.get("title", ""),
                summary=comm.get("summary", ""),
                keywords=comm.get("keywords", []),
                member_count=len(comm["chunk_ids"]),
                report_embedding=comm.get("report_embedding"),
                chunk_ids=comm["chunk_ids"],
            )
    return len(communities)


async def community_vectors(driver: AsyncDriver) -> list[dict[str, Any]]:
    """Communities that carry a report embedding, for ranked global search."""
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (comm:Community) WHERE comm.report_embedding IS NOT NULL
            RETURN comm.id AS id, comm.title AS title, comm.summary AS summary,
                   coalesce(comm.keywords, []) AS keywords,
                   comm.member_count AS member_count,
                   comm.report_embedding AS report_embedding
            """
        )
        return [dict(record) async for record in result]


async def list_communities(driver: AsyncDriver) -> list[dict[str, Any]]:
    async with driver.session() as session:
        result = await session.run(
            """
            MATCH (comm:Community)
            RETURN comm.id AS id, comm.title AS title, comm.summary AS summary,
                   coalesce(comm.keywords, []) AS keywords,
                   comm.member_count AS member_count
            ORDER BY comm.member_count DESC
            """
        )
        return [dict(record) async for record in result]

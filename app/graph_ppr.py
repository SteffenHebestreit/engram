"""Personalized-PageRank graph proximity over the Neo4j GDS plugin.

The optional "ppr" graph-proximity mode (HippoRAG-style activation spreading):
Chunk/Keyword nodes are projected into GDS memory once, then each search streams
a PageRank seeded on its direct hits and normalizes candidate scores against the
strongest seed. Benchmarks showed PPR adds no measured quality over per-hop decay
while being the costliest, fastest-growing store op (see docs/engram-db.md), so
decay is the default and this module is exercised only when
`graph_proximity_mode="ppr"`.

Everything degrades softly: no GDS plugin, an empty store, or a projection racing
an ingest drop all return None/no-op so the caller falls back to decay proximity —
search never breaks because this seam is unavailable.

Split out of the neo4j Store module (graph.py) — this is the most self-contained
cluster it held; graph.py re-exports these names so existing callers and test
monkeypatch seams (`graph.ppr_proximity`, `graph.invalidate_ppr_projection`,
`graph.gds_available`) keep working unchanged.
"""

from __future__ import annotations

from neo4j import AsyncDriver

from .config import get_settings
from .profiles import resolve_profile

# in-memory GDS projection used for personalized PageRank
PPR_GRAPH = "engram_ppr"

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


async def invalidate_ppr_projection(driver: AsyncDriver) -> None:
    """Drop the in-memory PPR graph so the next search re-projects it.

    Called after ingest/delete; the GDS projection is a snapshot and does not
    see store updates.
    """
    if not await gds_available(driver):
        return
    async with driver.session() as session:
        # YIELD a concrete column: the procedure's full row contains a
        # deprecated `schema` field that triggers a driver warning otherwise
        await session.run(
            "CALL gds.graph.drop($name, false) YIELD graphName RETURN graphName",
            name=PPR_GRAPH,
        )


async def _ensure_ppr_projection(driver: AsyncDriver) -> bool:
    """Project Chunk/Keyword nodes with undirected NEXT_CHUNK/HAS_KEYWORD
    relationships into GDS memory if not already there. False if the store
    has no chunks yet (nothing to project)."""
    async with driver.session() as session:
        result = await session.run(
            "CALL gds.graph.exists($name) YIELD exists RETURN exists",
            name=PPR_GRAPH,
        )
        record = await result.single()
        if record["exists"]:
            return True
        result = await session.run("MATCH (c:Chunk) RETURN count(c) AS n")
        record = await result.single()
        if record["n"] == 0:
            return False
        # node labels + relationship config come from the active graph profile
        # and are passed as parameters (injection-safe); the default profile
        # reproduces the original Chunk/Keyword + NEXT_CHUNK/HAS_KEYWORD graph
        labels, rel_config = resolve_profile(get_settings()).projection_spec()
        await session.run(
            "CALL gds.graph.project($name, $labels, $rel_config)",
            name=PPR_GRAPH,
            labels=labels,
            rel_config=rel_config,
        )
        return True


async def ppr_proximity(
    driver: AsyncDriver,
    seed_ids: list[str],
    candidate_ids: list[str],
    damping: float,
) -> dict[str, float] | None:
    """Graph proximity per candidate via personalized PageRank seeded on the
    direct hits (HippoRAG-style activation spreading).

    Each candidate's PPR score is normalized by the strongest seed's score and
    capped at 1.0, so the value is comparable to the decay-based proximity.
    Chunks reachable from several seeds over several paths accumulate
    activation, which a single best-path decay cannot express.

    Returns None when GDS is unavailable or there is nothing to rank, letting
    the caller fall back to decay-based proximity.
    """
    if not seed_ids or not candidate_ids:
        return None
    if not await gds_available(driver):
        return None
    try:
        if not await _ensure_ppr_projection(driver):
            return None
        async with driver.session() as session:
            result = await session.run(
                """
                MATCH (seed:Chunk) WHERE seed.id IN $seed_ids
                WITH collect(seed) AS seeds
                CALL gds.pageRank.stream($graph, {
                    sourceNodes: seeds,
                    dampingFactor: $damping,
                    maxIterations: 20
                })
                YIELD nodeId, score
                WITH gds.util.asNode(nodeId) AS n, score
                WHERE n:Chunk AND (n.id IN $seed_ids OR n.id IN $cand_ids)
                RETURN n.id AS id, score, n.id IN $seed_ids AS is_seed
                """,
                seed_ids=seed_ids,
                cand_ids=candidate_ids,
                graph=PPR_GRAPH,
                damping=damping,
            )
            rows = [dict(record) async for record in result]
    except Exception:
        # projection raced with an ingest drop, plugin misconfigured, ...:
        # degrade to decay-based proximity rather than failing the search
        return None

    max_seed = max((r["score"] for r in rows if r["is_seed"]), default=0.0)
    if max_seed <= 0:
        return None
    return {
        r["id"]: min(1.0, r["score"] / max_seed)
        for r in rows
        if not r["is_seed"]
    }

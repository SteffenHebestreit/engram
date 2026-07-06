import pytest

from engram.config import Settings
from engram.core.channels import VectorChannel
from engram.stores import graph
from engram.stores.store import Store, create_store
from engram.stores.store_neo4j import Neo4jStore


def test_create_store_defaults_to_embedded_engramdb():
    # ENGRAM_MODE defaults to "base" = base-layer-only on the embedded store
    from engram.stores.store_engramdb import EngramDBStore

    settings = Settings()
    assert settings.engram_mode == "base"
    assert settings.store_backend == "engramdb"
    store = create_store(settings)
    assert isinstance(store, EngramDBStore)
    assert isinstance(store, Store)


def test_graph_mode_selects_neo4j():
    settings = Settings(engram_mode="graph")
    assert settings.store_backend == "neo4j"
    store = create_store(settings)
    assert isinstance(store, Neo4jStore)
    # the Neo4j store satisfies the runtime-checkable Store protocol
    assert isinstance(store, Store)


def test_explicit_store_backend_overrides_mode():
    settings = Settings(engram_mode="base", store_backend="neo4j")
    assert settings.store_backend == "neo4j"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="ENGRAM_MODE"):
        Settings(engram_mode="turbo")


def test_pgvector_backend_is_selectable():
    from engram.stores.store_pgvector import PgvectorStore

    store = create_store(Settings(store_backend="pgvector"))
    assert isinstance(store, PgvectorStore)
    assert isinstance(store, Store)


def test_unknown_backend_raises_listing_options():
    with pytest.raises(KeyError, match="unknown store 'redis'.*neo4j"):
        create_store(Settings(store_backend="redis"))


def test_builtin_backend_with_failed_driver_import_reports_the_real_cause(monkeypatch):
    # a built-in backend whose driver import failed must NOT surface as
    # "unknown store" (reads as a name typo); it names the missing driver
    import engram.stores.store as store_mod

    monkeypatch.setitem(
        store_mod._import_failures, "fakedb", "No module named 'fakedb_driver'"
    )
    with pytest.raises(ImportError, match="fakedb_driver"):
        create_store(Settings(store_backend="fakedb"))


async def test_neo4j_store_vector_search_delegates_with_channel_index(monkeypatch):
    captured = {}

    async def fake_vector_search(driver, index_name, embedding, k, tenant_id=None):
        captured["args"] = (driver, index_name, embedding, k)
        return [{"id": "x"}]

    monkeypatch.setattr(graph, "vector_search", fake_vector_search)

    channel = VectorChannel(
        name="content",
        index="chunk_content_idx",
        embedding_prop="content_embedding",
        source="text",
        weight=1.0,
    )
    store = Neo4jStore(driver="sentinel-driver")
    out = await store.vector_search(channel, [0.1, 0.2], 5)

    assert out == [{"id": "x"}]
    # the store passes its own driver and the channel's index name through
    assert captured["args"] == ("sentinel-driver", "chunk_content_idx", [0.1, 0.2], 5)

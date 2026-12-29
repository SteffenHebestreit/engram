import uuid

import pytest

from engram.config import Settings, get_settings
from engram.core import schema
from engram.core.channels import VectorChannel

from .test_supersede import _found, _ingest, store  # noqa: F401 (fixture: every backend)


def test_signature_stable_and_changes_with_index_affecting_config():
    base = Settings()
    sig = schema.schema_signature(base)
    # deterministic
    assert sig == schema.schema_signature(Settings())
    # embedding model / dim are index-affecting
    assert schema.schema_signature(Settings(embedding_model="other")) != sig
    assert schema.schema_signature(Settings(embedding_dim=512)) != sig
    # adding a channel changes the signature
    extra = [
        VectorChannel(
            name="content",
            index="chunk_content_idx",
            embedding_prop="content_embedding",
            source="text",
            weight=1.0,
        ),
        VectorChannel(
            name="title",
            index="chunk_title_idx",
            embedding_prop="title_embedding",
            source="summary",
            weight=0.5,
        ),
    ]
    assert schema.schema_signature(Settings(vector_channels=extra)) != sig


def test_signature_ignores_non_index_affecting_tuning():
    # changing a fusion weight must NOT invalidate the indexes
    assert schema.schema_signature(Settings(retrieval_weight=0.4)) == schema.schema_signature(
        Settings()
    )


def test_guard_decision_first_run_and_match_are_fine():
    assert schema.schema_guard_decision(None, "sig", "error") is None
    assert schema.schema_guard_decision("sig", "sig", "error") is None


def test_guard_decision_error_mode_raises_on_mismatch():
    with pytest.raises(RuntimeError, match="signature mismatch"):
        schema.schema_guard_decision("old", "new", "error")


def test_guard_decision_warn_and_off_override():
    assert schema.schema_guard_decision("old", "new", "warn") == "warn"
    assert schema.schema_guard_decision("old", "new", "off") == "off"


SUMMARY = {"summary_channel_enabled": True}
KEYWORDS = {"keywords_channel_enabled": True}


def _accepts(stored: dict, now: dict) -> bool:
    """Whether a store built with the settings `stored` starts with the settings `now`."""
    settings = Settings(**now)
    try:
        schema.schema_guard_decision(
            schema.schema_signature(Settings(**stored)), schema.schema_signature(settings),
            "error", schema.wider_signatures(settings),
        )
    except RuntimeError:
        return False
    return True


def test_a_store_with_more_vectors_than_used_is_accepted():
    three = SUMMARY | KEYWORDS
    for stored in (three, SUMMARY, KEYWORDS):
        assert _accepts(stored, now={})
    assert _accepts(three, now=SUMMARY) and _accepts(three, now=KEYWORDS)
    # vectors that are used but missing, or of another kind, are still refused
    assert not _accepts({}, now=three) and not _accepts({}, now=SUMMARY)
    assert not _accepts(SUMMARY, now=KEYWORDS)
    assert not _accepts(three | {"embedding_model": "other"}, now={})
    assert not _accepts(three | {"passage_instruction": "passage: "}, now={})


def test_signature_of_a_store_from_before_0_14_is_recognized():
    settings = Settings(embedding_model="bge-m3", embedding_dim=1024)
    # what 0.13.0 records with this model, this dimension and its default channels
    recorded = "eaae9c4a3bfdcfbd025b18a00f389f4552c8d9fd323af41d46e50cddeabee6a2"
    assert recorded in schema.wider_signatures(settings)


async def test_store_with_three_vectors_per_chunk_opens_with_one(store, monkeypatch):  # noqa: F811
    def configure(channels: str, mode: str = "error") -> None:
        monkeypatch.setenv("SUMMARY_CHANNEL_ENABLED", channels)
        monkeypatch.setenv("KEYWORDS_CHANNEL_ENABLED", channels)
        monkeypatch.setenv("SCHEMA_GUARD_MODE", mode)
        get_settings.cache_clear()

    tenant, w = uuid.uuid4().hex, f"river{uuid.uuid4().hex}"
    try:
        configure("true", mode="warn")
        await store.init_schema()
        old = await _ingest(store, f"{w} old", tenant_id=tenant)
        kept = await _ingest(store, f"{w} kept", tenant_id=tenant, document_id=f"k{tenant}")

        configure("false")
        await store.init_schema()
        new = await _ingest(store, f"{w} new", tenant_id=tenant)
        # a new ingest of an old document reuses its vector and stores just that one
        await _ingest(store, f"{w} kept", tenant_id=tenant, document_id=f"k{tenant}")
        assert set(await _found(store, w, tenant_id=tenant)) == {old, kept, new}
        props = ["content_embedding", "summary_embedding"]
        for doc_id, held in ((old, True), (kept, False), (new, False)):
            (chunk,) = await store.fetch_document_chunks(doc_id, props)
            assert chunk["embeddings"]["content_embedding"] is not None
            assert (chunk["embeddings"]["summary_embedding"] is not None) == held

        # no way back without a new ingest: the newer chunks lack those vectors
        configure("true")
        with pytest.raises(RuntimeError, match="signature mismatch"):
            await store.init_schema()
    finally:
        for name in ("SUMMARY_CHANNEL_ENABLED", "KEYWORDS_CHANNEL_ENABLED", "SCHEMA_GUARD_MODE"):
            monkeypatch.delenv(name, raising=False)
        get_settings.cache_clear()

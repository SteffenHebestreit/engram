"""engramdb persistence: what survives a crash, a failed save and an upgrade."""

import asyncio
import os
import pickle
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from engram.config import Settings
from engram.core.channels import resolve_vector_channels
from engram.stores import engramdb_journal, store_engramdb
from engram.stores.store_engramdb import EngramDBStore

CONTENT = resolve_vector_channels(Settings())[0]


def _chunk(cid: str, text: str, vector, seq: int = 0, **extra) -> dict:
    return {
        "id": cid, "seq": seq, "text": text, "summary": "", "keywords": ["kw"],
        "embeddings": {"content_embedding": vector}, **extra,
    }


async def _open(path, **kwargs) -> EngramDBStore:
    store = EngramDBStore(str(path), **kwargs)
    await store.connect()
    return store


async def _state(store) -> tuple:
    """Everything a reader can observe, for before/after comparison."""
    return (
        sorted((d["id"], tuple(d["sources"]), bool(d["invalidated_at"]))
               for d in await store.list_documents()),
        [(h["id"], round(h["score"], 5))
         for h in await store.vector_search(CONTENT, [1.0, 0.2, 0.0], 10)],
        [(h["id"], round(h["score"], 5)) for h in await store.fulltext_search("alpha", 10)],
        store._feedback,
    )


async def test_acknowledged_writes_survive_a_killed_process(tmp_path):
    path = tmp_path / "db.pickle"
    script = textwrap.dedent(f"""
        import asyncio, os
        from engram.stores.store_engramdb import EngramDBStore
        def chunk(cid, text, v):
            return {{"id": cid, "seq": 0, "text": text, "summary": "", "keywords": [],
                    "embeddings": {{"content_embedding": v}}}}
        async def main():
            s = EngramDBStore({str(path)!r})
            await s.connect()
            await s.save_document("a", "A", ["s1"], [chunk("a:0", "alpha one", [1, 0, 0])])
            await s.save_document("b", "B", ["s1"], [chunk("b:0", "beta", [0, 1, 0])])
            await s.add_document_source("a", "s2")
            await s.invalidate_document("b")
            await s.record_feedback("q", ["a:0"])
            await s.save_document("c", "C", ["s1"], [chunk("c:0", "gone", [0, 0, 1])])
            await s.delete_document("c")
            os._exit(9)  # no close(), no atexit
        asyncio.run(main())
    """)
    root = Path(__file__).resolve().parents[1]
    done = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-c", script], cwd=root,
        env={**os.environ, "PYTHONPATH": str(root)}, capture_output=True, text=True,
    )
    assert done.returncode == 9, done.stderr

    store = await _open(path)
    docs = {d["id"]: d for d in await store.list_documents()}
    assert set(docs) == {"a", "b"}
    assert docs["a"]["sources"] == ["s1", "s2"]
    assert await store.invalidated_documents(["a", "b"]) == {"b"}
    assert [h["id"] for h in await store.fulltext_search("alpha", 5)] == ["a:0"]
    assert len(store._feedback) == 1
    await store.close()


async def test_reopen_after_close_and_after_journal_replay_agree(tmp_path):
    store = await _open(tmp_path / "db.pickle")
    await store.save_document("a", "A", ["s"], [
        _chunk("a:0", "alpha one", [1, 0, 0]), _chunk("a:1", "alpha alpha", [1, 1, 0], 1)])
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    await store.save_document("a", "A2", ["s"], [_chunk("a:0", "alpha new", [1, 0, 1])])
    await store.record_feedback("q", ["a:0"])
    want = await _state(store)

    store._files.release()  # the process died here: journal only
    replayed = await _open(tmp_path / "db.pickle")
    assert await _state(replayed) == want
    await replayed.close()
    reopened = await _open(tmp_path / "db.pickle")
    assert await _state(reopened) == want
    await reopened.close()


async def test_failed_snapshot_keeps_the_previous_one(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.close()
    good = path.read_bytes()

    store = await _open(path)
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "alpha", [0, 1, 0])])

    def broken_dump(state, f, protocol=None):
        f.write(b"half a snapsh")
        raise OSError("disk full")

    with monkeypatch.context() as m:
        m.setattr(engramdb_journal.pickle, "dump", broken_dump)
        await store.close()  # reported in the log: the journal has everything
    assert path.read_bytes() == good
    assert not list(tmp_path.glob("*.tmp"))

    store = await _open(path)  # and the write since then is still in the journal
    assert {d["id"] for d in await store.list_documents()} == {"a", "b"}
    await store.close()


async def test_torn_tail_is_dropped_and_writing_continues(tmp_path):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    store._files.release()
    journal = tmp_path / "db.pickle.journal"
    journal.write_bytes(journal.read_bytes()[:-7])  # power loss inside b's frame

    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a"}
    first = tmp_path / "db.pickle.journal.unread"  # set aside, not destroyed
    kept = first.read_bytes()
    assert kept
    await store.save_document("c", "C", ["s"], [_chunk("c:0", "gamma", [0, 0, 1])])
    store._files.release()
    journal.write_bytes(journal.read_bytes()[:-9])  # and again
    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a"}
    assert first.read_bytes() == kept
    assert (tmp_path / "db.pickle.journal.unread.1").exists()
    await store.close()


@pytest.mark.skipif(os.name == "nt", reason="Windows cannot fsync a directory at all")
async def test_a_mount_that_cannot_fsync_directories_loses_nothing(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])

    def refuse(target, flags, *args, **kwargs):
        raise OSError(22, "Invalid argument")

    with monkeypatch.context() as m:
        m.setattr(engramdb_journal.os, "open", refuse)
        store._fold()
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    store._files.release()
    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a", "b"}
    await store.close()


async def test_journal_of_a_missing_snapshot_is_set_aside(tmp_path):
    """Someone restores an older snapshot: the journal beside it continues another
    state, so it cannot be applied, but its writes must not be destroyed either."""
    path = tmp_path / "db.pickle"
    journal = tmp_path / "db.pickle.journal"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.close()
    backup = path.read_bytes()
    store = await _open(path)
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    await store.close()
    store = await _open(path)
    await store.save_document("c", "C", ["s"], [_chunk("c:0", "gamma", [0, 0, 1])])
    store._files.release()
    unapplied = journal.read_bytes()
    path.write_bytes(backup)

    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a"}
    assert (tmp_path / "db.pickle.journal.unread").read_bytes() == unapplied
    await store.close()


async def test_journal_of_an_older_generation_is_not_replayed(tmp_path):
    """A crash after the new snapshot was renamed but before the journal restarted
    must not apply the same writes twice."""
    path = tmp_path / "db.pickle"
    journal = tmp_path / "db.pickle.journal"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.record_feedback("q", ["a:0"])
    old_journal = journal.read_bytes()
    await store.close()
    journal.write_bytes(old_journal)

    store = await _open(path)
    assert len(store._feedback) == 1
    await store.close()


async def test_failed_write_changes_nothing(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])

    def no_space(f, data):
        f.write(data[: len(data) // 2])
        raise OSError("no space left on device")

    with monkeypatch.context() as m:
        m.setattr(store._files, "_write", no_space)
        with pytest.raises(OSError):
            await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    assert {d["id"] for d in await store.list_documents()} == {"a"}
    await store.save_document("c", "C", ["s"], [_chunk("c:0", "gamma", [0, 0, 1])])
    store._files.release()
    store = await _open(path)  # c is not stranded behind b's rolled-back frame
    assert {d["id"] for d in await store.list_documents()} == {"a", "c"}
    await store.close()


def _slow_disk(store, monkeypatch, seconds: float) -> None:
    append = store._files.append

    def slow(op):
        time.sleep(seconds)
        append(op)

    monkeypatch.setattr(store._files, "append", slow)


async def test_searches_go_on_while_the_disk_is_slow(tmp_path, monkeypatch):
    store = await _open(tmp_path / "db.pickle")
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    _slow_disk(store, monkeypatch, 0.5)
    saving = asyncio.create_task(
        store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])]))
    await asyncio.sleep(0.05)
    started = time.perf_counter()
    hits = await store.vector_search(CONTENT, [0.0, 1.0, 0.0], 5)
    assert time.perf_counter() - started < 0.25
    assert [h["id"] for h in hits] == ["a:0"]  # not visible before it is durable
    await saving
    assert (await store.vector_search(CONTENT, [0.0, 1.0, 0.0], 1))[0]["id"] == "b:0"
    await store.close()


async def test_concurrent_and_cancelled_writes_keep_memory_and_disk_equal(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    _slow_disk(store, monkeypatch, 0.02)
    # each of these reads the sources it adds to: none may be lost
    writes = [asyncio.create_task(store.add_document_source("a", f"s{i}")) for i in range(12)]
    writes += [
        asyncio.create_task(
            store.save_document(f"d{i}", "", ["s"], [_chunk(f"d{i}:0", "alpha", [1, 0, i])]))
        for i in range(12)
    ]
    await asyncio.sleep(0.05)
    for task in writes[::3]:
        task.cancel()  # a client that hung up
    await asyncio.gather(*writes, return_exceptions=True)
    await asyncio.gather(*store._writes)
    in_memory = await _state(store)
    sources = next(d for d in await store.list_documents() if d["id"] == "a")["sources"]
    assert {"s", "s1", "s2", "s4", "s5"} <= set(sources)
    store._files.release()
    store = await _open(path)
    assert await _state(store) == in_memory
    await store.close()


async def test_a_write_that_arrives_during_close_is_refused_not_lost(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    _slow_disk(store, monkeypatch, 0.1)

    def save(name):
        return store.save_document(name, "", ["s"], [_chunk(f"{name}:0", "alpha", [1, 0, 0])])

    under_way = asyncio.create_task(save("a"))
    await asyncio.sleep(0.02)
    closing = asyncio.create_task(store.close())
    await asyncio.sleep(0.02)
    late = asyncio.create_task(save("b"))
    await asyncio.gather(under_way, closing)
    with pytest.raises(RuntimeError, match="not open"):
        await late
    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a"}
    await store.close()


async def test_second_process_on_the_same_path_is_refused(tmp_path):
    store = await _open(tmp_path / "db.pickle")
    with pytest.raises(RuntimeError, match="in use by another process"):
        await _open(tmp_path / "db.pickle")
    await store.close()
    await (await _open(tmp_path / "db.pickle")).close()


async def test_configuration_wins_over_the_snapshot(tmp_path):
    path = tmp_path / "db.pickle"
    store = await _open(path, quantization="f16", tenant_overfetch=8)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.close()
    store = await _open(path, quantization="b1", tenant_overfetch=3)
    assert (store._quant, store._tenant_overfetch) == ("b1", 3)
    assert store._columns["content_embedding"].quantization == "b1"
    await store.close()


async def test_opens_a_snapshot_written_before_the_journal_existed(tmp_path):
    """The exact attribute dump engram <= 0.9 pickled on close()."""
    path = tmp_path / "db.pickle"
    rec = {
        "id": "a:0", "doc_id": "a", "seq": 0, "text": "Prüfung alpha", "summary": "",
        "keywords": ["kw"], "sparse_weights": None, "near_dup_of": None,
        "tenant_id": None, "context": "",
        "embeddings": {"content_embedding": np.asarray([1, 0, 0], dtype=np.float32)},
    }
    path.write_bytes(pickle.dumps({
        "_quant": "f16", "_tenant_overfetch": 8, "_vec_dirty": False,
        "_docs": {"a": {"title": "A", "sources": ["s"], "created_at": 1.7e9}},
        "_chunks": {"a:0": rec}, "_doc_chunks": {"a": ["a:0"]},
        "_keyword_index": {"kw": {"a:0"}}, "_postings": {"alpha": {"a:0": 1}},
        "_doc_len": {"a:0": 2},
        "_feedback": [{"query": "q", "query_id": None, "chunk_ids": ["a:0"],
                       "q_emb": np.asarray([1, 0, 0], dtype=np.float32)}],
    }))
    store = await _open(path)
    await store.init_schema()  # unsigned: adopted, not refused
    assert [h["id"] for h in await store.fulltext_search("PRÜFUNG", 5)] == ["a:0"]
    assert [h["id"] for h in await store.memory_candidates([1, 0, 0], 0.5, 5)] == ["a:0"]
    await store.close()
    store = await _open(path)
    assert (await store.get_document("a"))["chunk_count"] == 1
    await store.close()


async def test_snapshot_with_foreign_types_is_refused(tmp_path):
    path = tmp_path / "db.pickle"
    path.write_bytes(pickle.dumps({"_docs": {}, "x": os.path.join}))
    with pytest.raises(pickle.UnpicklingError, match="unexpected type"):
        await _open(path)


async def test_runtime_compaction_folds_a_large_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(store_engramdb, "_COMPACT_MIN_BYTES", 2000)
    store = await _open(tmp_path / "db.pickle")
    for i in range(40):
        await store.save_document("a", "A", ["s"], [_chunk("a:0", f"alpha {i}", [1, 0, i])])
    assert store._files.journal_bytes < 5000
    store._files.release()
    store = await _open(tmp_path / "db.pickle")
    assert [h["text"] for h in await store.fulltext_search("alpha", 5)] == ["alpha 39"]
    await store.close()


async def test_failed_compaction_does_not_fail_the_write(tmp_path, monkeypatch):
    monkeypatch.setattr(store_engramdb, "_COMPACT_MIN_BYTES", 100)
    store = await _open(tmp_path / "db.pickle")
    attempts = []

    def no_space(state):
        attempts.append(1)
        raise OSError("no space left on device")

    with monkeypatch.context() as m:
        m.setattr(store._files, "write_snapshot", no_space)
        for i in range(30):
            await store.save_document(f"d{i}", "", ["s"], [_chunk(f"d{i}:0", "alpha", [1, 0, i])])
    assert 1 <= len(attempts) < 15  # retried as the journal grows, not on every write
    store._files.release()
    store = await _open(tmp_path / "db.pickle")
    assert len(await store.list_documents()) == 30
    await store.close()


async def test_writes_go_on_after_the_journal_could_not_be_restarted(tmp_path, monkeypatch):
    path = tmp_path / "db.pickle"
    store = await _open(path)
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])

    def no_space(f, data):
        raise OSError("no space left on device")

    with monkeypatch.context() as m:
        m.setattr(store._files, "_write", no_space)
        store._fold()  # the snapshot is written, the journal that follows it is not
        with pytest.raises(OSError):
            await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    await store.save_document("c", "C", ["s"], [_chunk("c:0", "gamma", [0, 0, 1])])
    store._files.release()
    store = await _open(path)
    assert {d["id"] for d in await store.list_documents()} == {"a", "c"}
    await store.close()


async def test_schema_guard_covers_the_embedded_store(tmp_path, monkeypatch):
    def configure(**over):
        settings = Settings(**over)
        monkeypatch.setattr("engram.config.get_settings", lambda: settings)

    path = tmp_path / "db.pickle"
    configure(embedding_model="one")
    store = await _open(path)
    await store.init_schema()
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.close()

    configure(embedding_model="two")
    store = await _open(path)
    with pytest.raises(RuntimeError, match="signature mismatch"):
        await store.init_schema()
    store._files.release()
    configure(embedding_model="two", schema_guard_mode="warn")
    store = await _open(path)
    await store.init_schema()
    await store.close()


async def test_vectors_of_another_dimension_are_rejected_before_writing():
    store = EngramDBStore()
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0])])
    await store.save_document("b", "B", ["s"], [_chunk("b:0", "beta", [0, 1, 0])])
    with pytest.raises(ValueError, match="4 dimensions, the store holds 3"):
        await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0, 0])])
    assert (await store.get_document("a"))["chunk_count"] == 1  # old version intact
    with pytest.raises(ValueError, match="query embedding has 4 dimensions"):
        await store.vector_search(CONTENT, [1, 0, 0, 0], 3)
    # a store emptied of everything else takes the new dimension
    await store.delete_document("b")
    await store.save_document("a", "A", ["s"], [_chunk("a:0", "alpha", [1, 0, 0, 0])])
    assert len(await store.vector_search(CONTENT, [1, 0, 0, 0], 3)) == 1

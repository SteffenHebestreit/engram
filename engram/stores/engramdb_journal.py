"""Durability for the embedded engramdb store: snapshot + append-only journal.

The snapshot (`path`) is the whole state at one point in time; the journal
(`path.journal`) holds every write since. A write is durable once its frame is on
disk, so a crash, OOM kill or power loss costs at most the write in flight.

  * snapshot: written to a temp file, fsynced, then atomically renamed — a
    failure at any point leaves the previous snapshot intact.
  * journal:  length + CRC per frame; replay stops at the first damaged frame
    (normally the torn tail of a crash). What it cannot use is set aside as
    `path.journal.unread` (`.unread.1`, ...), not destroyed.
  * generation: each snapshot names the one journal that continues it. A crash
    between "new snapshot renamed" and "journal restarted" leaves a journal of
    the previous generation, which is recognized and discarded, not replayed twice.
  * lock: one process per path. A second one would silently overwrite the first.

Files are pickles for compatibility with existing snapshots, but are read through
an unpickler that only constructs plain containers and numpy arrays.
"""

from __future__ import annotations

import io
import logging
import os
import pickle
import struct
import zlib
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_MAGIC = b"EDBJ1\n"
_HEADER = struct.Struct("<Q")  # generation
_FRAME = struct.Struct("<QI")  # payload length, crc32

_NUMPY_NAMES = {"_reconstruct", "ndarray", "dtype", "scalar", "_frombuffer"}


class _DataUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if module.split(".")[0] == "numpy" and name in _NUMPY_NAMES:
            return super().find_class(module, name)
        if module == "builtins" and name in {"set", "frozenset", "bytearray", "complex"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unexpected type in engramdb file: {module}.{name}")


def _loads(data: bytes) -> Any:
    return _DataUnpickler(io.BytesIO(data)).load()


class Persistence:
    """The files of one store. `load()` first, then `append()` per write."""

    def __init__(self, path: str | Path, fsync: bool = True) -> None:
        self.path = Path(path)
        self.journal_path = self.path.with_name(self.path.name + ".journal")
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._fsync = fsync
        self._lock = None
        self._journal = None
        self._generation = 0
        self.snapshot_bytes = 0

    # ── lifecycle ────────────────────────────────────────────────────────────
    def load(self) -> tuple[dict[str, Any] | None, list[Any]]:
        """Lock the store and return (snapshot state or None, journaled writes)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._acquire_lock()
        try:
            state = None
            if self.path.exists():
                with open(self.path, "rb") as f:
                    state = _DataUnpickler(f).load()
                self.snapshot_bytes = self.path.stat().st_size
                self._generation = int(state.get("generation", 0))
            return state, self._open_journal()
        except BaseException:
            self.release()
            raise

    def release(self) -> None:
        """Close the files and drop the lock (without writing a snapshot)."""
        if self._journal is not None:
            self._journal.close()
            self._journal = None
        if self._lock is not None:
            self._lock.close()  # closing the descriptor releases the OS lock
            self._lock = None

    def _acquire_lock(self) -> None:
        f = open(self.lock_path, "a+b")
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import errno
                import fcntl

                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except OSError as exc:
                    if exc.errno not in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES):
                        # a filesystem without locks (some network mounts)
                        log.warning("engramdb: cannot lock %s (%s)", self.lock_path, exc)
                    else:
                        raise
        except OSError as exc:
            f.close()
            raise RuntimeError(
                f"engramdb file {self.path} is in use by another process. The embedded "
                "store is single-process: run one API worker, or use the postgres/graph "
                "mode to share a corpus between processes."
            ) from exc
        self._lock = f

    # ── journal ──────────────────────────────────────────────────────────────
    def _open_journal(self) -> list[Any]:
        ops: list[Any] = []
        if self.journal_path.exists():
            data = self.journal_path.read_bytes()
            head = len(_MAGIC) + _HEADER.size
            generation = None
            if data.startswith(_MAGIC) and len(data) >= head:
                (generation,) = _HEADER.unpack_from(data, len(_MAGIC))
            if generation == self._generation:
                end = self._read_frames(data, head, ops)
                if end < len(data):
                    self._set_aside(data[end:], "an unfinished or damaged write")
                self._journal = open(self.journal_path, "r+b", buffering=0)
                self._journal.truncate(end)
                self._journal.seek(end)
                return ops
            # an older generation is already part of the snapshot. Anything else
            # belongs to a snapshot that is no longer here (replaced by a backup?)
            if len(data) > head and (generation is None or generation > self._generation):
                self._set_aside(data, "a journal that does not continue this snapshot")
        self._start_journal()
        return ops

    def _set_aside(self, data: bytes, what: str) -> None:
        stem, n = self.path.name + ".journal.unread", 0
        while True:  # never over what an earlier incident left there
            kept = self.path.with_name(f"{stem}.{n}" if n else stem)
            try:
                f = open(kept, "xb")
                break
            except FileExistsError:
                n += 1
        with f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())  # the journal is truncated next
        log.warning("engramdb: ignored %s (%d bytes, kept in %s)", what, len(data), kept)

    def _read_frames(self, data: bytes, pos: int, ops: list[Any]) -> int:
        while pos + _FRAME.size <= len(data):
            length, crc = _FRAME.unpack_from(data, pos)
            payload = data[pos + _FRAME.size : pos + _FRAME.size + length]
            if len(payload) < length or zlib.crc32(payload) != crc:
                break
            ops.append(_loads(payload))
            pos += _FRAME.size + length
        return pos

    def _start_journal(self) -> None:
        if self._journal is not None:
            self._journal.close()
            self._journal = None  # until the new one has its header on disk
        # unbuffered: after a failed write nothing may linger and reach the disk later
        f = open(self.journal_path, "w+b", buffering=0)
        try:
            self._write(f, _MAGIC + _HEADER.pack(self._generation))
        except BaseException:
            f.close()
            raise
        self._journal = f

    def _write(self, f, data: bytes) -> None:
        rest = memoryview(data)
        while rest:
            rest = rest[f.write(rest) :]
        if self._fsync:
            os.fsync(f.fileno())

    def append(self, op: Any) -> None:
        """Make one write durable. On failure (disk full) the partial frame is
        rolled back so later writes are not stranded behind it."""
        if self._lock is None:
            raise RuntimeError(f"engramdb file {self.path} is not open (connect() first)")
        payload = pickle.dumps(op, protocol=pickle.HIGHEST_PROTOCOL)
        if self._journal is None:  # restarting it after a snapshot had failed
            self._start_journal()
        start = self._journal.tell()
        try:
            self._write(
                self._journal, _FRAME.pack(len(payload), zlib.crc32(payload)) + payload
            )
        except BaseException:
            self._journal.truncate(start)
            self._journal.seek(start)
            raise

    @property
    def journal_bytes(self) -> int:
        """Size of the writes not yet folded into the snapshot."""
        if self._journal is None:
            return 0
        return self._journal.tell() - len(_MAGIC) - _HEADER.size

    # ── snapshot ─────────────────────────────────────────────────────────────
    def write_snapshot(self, state: dict[str, Any]) -> None:
        """Atomically replace the snapshot and start the journal that follows it."""
        tmp = self.path.with_name(self.path.name + ".tmp")
        generation = self._generation + 1
        try:
            with open(tmp, "wb") as f:
                pickle.dump(
                    {**state, "generation": generation}, f, protocol=pickle.HIGHEST_PROTOCOL
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        # from here on the new snapshot counts: writes must go to the journal that
        # continues it, whatever else fails, or the next start would discard them
        self._generation = generation
        self._sync_dir()
        self._start_journal()
        self.snapshot_bytes = self.path.stat().st_size

    def _sync_dir(self) -> None:
        if os.name == "nt":  # directories cannot be fsynced on Windows
            return
        try:
            fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        except OSError as exc:  # some network and FUSE mounts refuse it
            log.warning("engramdb: cannot fsync %s (%s)", self.path.parent, exc)

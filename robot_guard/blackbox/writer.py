"""Crash-safe, append-only, hash-chained JSONL writer for the black box.

One ``ChainLog`` per chain file (``events.jsonl``, ``state.jsonl``,
``claude.jsonl``). Guarantees:

- Every line is chained (``seq``, ``id``, ``prev``, ``h``; see schema.py) and
  written with one unbuffered ``write`` per line, so a SIGKILL leaves at most
  one partial last line, which ``verify`` flags as ``truncated_tail``.
- Lines reach the OS immediately (they survive a killed process). ``fsync``
  happens on critical kinds and at least once per second while lines keep
  coming, plus on close. Note: on macOS ``fsync`` hands the data to the drive
  but does not force its cache (that needs ``F_FULLFSYNC``), so power-loss
  durability there is best effort.
- Appends are thread-safe. A signal handler that wants to write (the
  recorder's SIGTERM close) never interrupts an append half-way: see
  ``critical`` and ``run_outside_critical``.

A write failure raises ``BlackBoxError``. The partial bytes of that line are cut
off again (``ftruncate`` to where the line started) and the log is closed: every
later append raises too, so a failed write never leaves a broken line in the middle
of the chain with good lines glued after it. Callers on the safety path treat that
as fail-closed (no actuation without a record).
"""

from __future__ import annotations

import os
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .schema import CHAINS, GENESIS, canonical, hash_line, make_id

FSYNC_INTERVAL_S = 1.0

# Kinds that are fsynced at once: the moments an investigator needs most.
SYNC_KINDS = frozenset({
    "guard.decision", "witness.violation", "monitor.estop", "estop.reset", "error", "run.start", "run.end",
})


class BlackBoxError(RuntimeError):
    """The black box could not record a line. Nothing should actuate unrecorded."""


def utc_now() -> str:
    """Wall-clock time as ISO 8601 UTC with microseconds, e.g. 2026-11-28T00:30:17.123456Z."""
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def read_lines(path: Path) -> tuple[list[bytes], bool]:
    """Complete lines of a JSONL file and whether a partial last line was dropped."""
    data = path.read_bytes()
    if not data:
        return [], False
    parts = data.split(b"\n")
    tail = parts.pop()          # b"" when the file ends with a newline
    return parts, tail != b""


# ---------- signal-safe critical sections ----------

_local = threading.local()
_deferred: list[Callable[[], None]] = []


@contextmanager
def critical() -> Iterator[None]:
    """Mark the current thread as inside a write that must not be interleaved.

    A Python signal handler runs in the main thread between bytecodes. If it
    wrote to a chain while the main thread was half-way through an append, the
    chain would fork. ``run_outside_critical`` defers such work to the end of
    the outermost critical section instead.
    """
    _local.depth = getattr(_local, "depth", 0) + 1
    try:
        yield
    finally:
        _local.depth -= 1
        if _local.depth == 0 and _deferred and threading.current_thread() is threading.main_thread():
            pending = list(_deferred)
            _deferred.clear()
            for fn in pending:
                fn()


def in_critical() -> bool:
    """True if the current thread is inside ``critical()``."""
    return getattr(_local, "depth", 0) > 0


def run_outside_critical(fn: Callable[[], None]) -> None:
    """Run ``fn`` now, or right after the current thread leaves its critical section."""
    if in_critical():
        _deferred.append(fn)
    else:
        fn()


# ---------- the chain ----------

class ChainLog:
    """Append-only hash-chained JSONL file (a new file; never resumes or rewrites).

    ``append(body)`` fills ``seq``, ``id``, ``prev`` and ``h`` and returns the
    full line. ``count`` and ``head`` are the number of lines and the last ``h``.
    """

    def __init__(self, path: str | Path, chain: str, *, fsync_interval: float = FSYNC_INTERVAL_S):
        if chain not in CHAINS:
            raise ValueError(f"unknown chain {chain!r}")
        self.path = Path(path)
        self.chain = chain
        self.count = 0
        self.head = GENESIS
        self.fsync_interval = fsync_interval
        self._lock = threading.RLock()
        self._last_sync = time.monotonic()
        self.broken: str | None = None   # why appends are refused after a failed write
        try:
            self._fd: int | None = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_APPEND, 0o644)
        except OSError as e:
            raise BlackBoxError(f"cannot create {self.path}: {e}") from e

    @property
    def closed(self) -> bool:
        return self._fd is None

    def append(self, body: Mapping[str, Any], *, sync: bool = False) -> dict[str, Any]:
        """Chain and write one line. ``sync`` forces an fsync (also forced for SYNC_KINDS)."""
        with self._lock, critical():
            if self._fd is None:
                raise BlackBoxError(f"{self.path.name} is closed" + (f" after a failed write: {self.broken}"
                                                                      if self.broken else ""))
            seq = self.count + 1
            line = {k: v for k, v in body.items() if k not in ("seq", "id", "prev", "h")}
            line.update(seq=seq, id=make_id(self.chain, seq), prev=self.head)
            line["h"] = hash_line(self.head, line)
            self._write_all(canonical(line) + b"\n")
            self.count, self.head = seq, line["h"]
            if sync or line.get("kind") in SYNC_KINDS or time.monotonic() - self._last_sync >= self.fsync_interval:
                self._fsync()
            return line

    def fsync(self) -> None:
        """Force buffered lines to disk."""
        with self._lock, critical():
            if self._fd is not None:
                self._fsync()

    def close(self) -> None:
        """fsync and close. Idempotent."""
        with self._lock, critical():
            if self._fd is None:
                return
            fd, self._fd = self._fd, None
            try:
                os.fsync(fd)
            except OSError as e:
                raise BlackBoxError(f"fsync of {self.path.name} failed: {e}") from e
            finally:
                os.close(fd)

    def _write_all(self, data: bytes) -> None:
        assert self._fd is not None
        view = memoryview(data)
        start: int | None = None
        try:
            start = os.lseek(self._fd, 0, os.SEEK_END)   # where this line begins (O_APPEND: the end)
            while view:
                n = os.write(self._fd, view)
                view = view[n:]
        except OSError as e:
            self._break(start, f"write failed: {e}")
            raise BlackBoxError(f"write to {self.path.name} failed: {e}") from e

    def _break(self, start: int | None, why: str) -> None:
        """After a failed write: cut the partial line off and refuse every later append."""
        fd, self._fd = self._fd, None
        self.broken = why
        if fd is None:
            return
        try:
            if start is not None:
                os.ftruncate(fd, start)
        except OSError:
            pass   # cannot cut it: verify reports the partial last line as truncated_tail
        finally:
            os.close(fd)

    def _fsync(self) -> None:
        assert self._fd is not None
        try:
            os.fsync(self._fd)
        except OSError as e:
            raise BlackBoxError(f"fsync of {self.path.name} failed: {e}") from e
        self._last_sync = time.monotonic()

    def __enter__(self) -> ChainLog:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

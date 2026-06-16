"""
HTTP Chunked Transfer-Encoding Streaming Parser
================================================

A state-machine driven parser that consumes arbitrary byte fragments from a
TCP socket and reassembles them into complete chunk data — correctly handling
the hardest boundary-split cases (hex length straddling fragments, CRLF split
across fragments, etc.).

State Machine
-------------

    ┌──────────────────────────────────────────────────────┐
    │                                                      │
    ▼                                                      │
  ┌──────┐  hex digits   ┌──────────┐  \\r   ┌───────────┐│
  │ SIZE │──────────────▶│ SIZE_CR  │─────▶│  SIZE_LF  ││
  └──────┘               └──────────┘       └─────┬─────┘│
     │  \\r (no hex yet)      │  \\r             │  \\n   │
     ▼                       │                  ▼        │
  ┌──────────┐               │             ┌──────────┐  │
  │ SIZE_CR  │               │   size>0    │  DATA    │◀─┘
  └──────────┘               │             └────┬─────┘
                             │                  │ remaining==0
                             │                  ▼
                             │             ┌──────────┐  \\r   ┌───────────┐
                             │             │ DATA_CR  │─────▶│  DATA_LF  │
                             │             └──────────┘       └─────┬─────┘
                             │                                       │  \\n
                             │    size==0                            │
                             └──────────────────┐                    │
                                                 ▼                    │
                                           ┌──────────┐              │
                                           │ TRAILER  │◀─────────────┘
                                           └────┬─────┘
                                                │ empty line (\\r\\n)
                                                ▼
                                           ┌──────────┐
                                           │   DONE   │
                                           └──────────┘

Buffer Management
-----------------
A single ``bytearray`` (``_buf``) accumulates residual bytes that could not
be fully consumed during the current ``feed()`` call.  On each call:

1. Append the new fragment to ``_buf``.
2. Parse from the front of ``_buf``, consuming complete tokens.
3. ``_buf`` keeps only the unconsumed tail for the next ``feed()``.

In the ``SIZE`` state we scan for ``\\r\\n`` to find the end of the size
line; if it is not yet present we simply wait.  In the ``DATA`` state we
consume ``_remaining`` bytes of payload; if the buffer holds fewer bytes we
take what is available and decrement the counter.

Malicious-Chunk Defense
-----------------------
Two configurable hard limits prevent memory exhaustion:

* ``MAX_CHUNK_SIZE`` (default 16 MiB) — reject any chunk whose declared size
  exceeds this threshold.
* ``MAX_SIZE_LINE`` (default 128 bytes) — reject any size line (including
  optional chunk-extensions) that grows beyond this length.  A legitimate
  32-bit hex value is at most 8 characters; 128 bytes is extremely generous.

When a limit is breached the parser enters the ``ERROR`` state and raises
``ChunkedParseError``.  The caller must close the connection.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Callable, Optional


class ChunkedParseError(Exception):
    pass


class State(enum.Enum):
    SIZE = "SIZE"
    SIZE_CR = "SIZE_CR"
    SIZE_LF = "SIZE_LF"
    DATA = "DATA"
    DATA_CR = "DATA_CR"
    DATA_LF = "DATA_LF"
    TRAILER = "TRAILER"
    TRAILER_CR = "TRAILER_CR"
    TRAILER_LF = "TRAILER_LF"
    DONE = "DONE"
    ERROR = "ERROR"


@dataclass
class ChunkedParser:
    MAX_CHUNK_SIZE: int = 16 * 1024 * 1024
    MAX_SIZE_LINE: int = 128

    state: State = field(default=State.SIZE, init=False)
    _buf: bytearray = field(default_factory=bytearray, init=False, repr=False)
    _size_line: bytearray = field(default_factory=bytearray, init=False, repr=False)
    _remaining: int = field(default=0, init=False)
    on_data: Optional[Callable[[bytes], None]] = field(default=None, init=True, repr=False)
    on_done: Optional[Callable[[], None]] = field(default=None, init=True, repr=False)

    def feed(self, data: bytes | bytearray | memoryview) -> None:
        self._buf.extend(data)
        self._pump()

    def _pump(self) -> None:
        while self.state not in (State.DONE, State.ERROR) and self._buf:
            handler = {
                State.SIZE: self._handle_size,
                State.SIZE_CR: self._handle_size_cr,
                State.SIZE_LF: self._handle_size_lf,
                State.DATA: self._handle_data,
                State.DATA_CR: self._handle_data_cr,
                State.DATA_LF: self._handle_data_lf,
                State.TRAILER: self._handle_trailer,
                State.TRAILER_CR: self._handle_trailer_cr,
                State.TRAILER_LF: self._handle_trailer_lf,
            }[self.state]
            if not handler():
                break

    # ── SIZE ──────────────────────────────────────────────────────────

    def _handle_size(self) -> bool:
        idx_crlf = self._buf.find(b"\r\n")
        if idx_crlf != -1:
            self._size_line.extend(self._buf[:idx_crlf])
            del self._buf[:idx_crlf + 2]
            self._check_size_line_limit()
            self._commit_size_line()
            return True

        idx_cr = self._buf.find(b"\r")
        if idx_cr != -1:
            self._size_line.extend(self._buf[:idx_cr])
            del self._buf[:idx_cr + 1]
            self._check_size_line_limit()
            self.state = State.SIZE_CR
            return True

        self._size_line.extend(self._buf)
        self._buf.clear()
        self._check_size_line_limit()
        return False

    def _handle_size_cr(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\n"):
            self._commit_size_line()
            return True
        self._size_line.append(ord(b"\r"))
        self._size_line.append(b)
        self._check_size_line_limit()
        self.state = State.SIZE
        return True

    def _handle_size_lf(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\n"):
            self._commit_size_line()
            return True
        self._error("expected LF after CR in size line")
        return False

    def _commit_size_line(self) -> None:
        line = bytes(self._size_line)
        self._size_line.clear()
        semi = line.find(b";")
        size_part = line[:semi] if semi != -1 else line
        try:
            size = int(size_part, 16)
        except ValueError:
            self._error(f"invalid chunk size: {size_part!r}")
            return

        if size > self.MAX_CHUNK_SIZE:
            self._error(
                f"chunk size {size} exceeds limit {self.MAX_CHUNK_SIZE}"
            )
            return

        if size == 0:
            self.state = State.TRAILER
        else:
            self._remaining = size
            self.state = State.DATA

    # ── DATA ──────────────────────────────────────────────────────────

    def _handle_data(self) -> bool:
        if self._remaining == 0:
            self.state = State.DATA_CR
            return True

        take = min(self._remaining, len(self._buf))
        chunk = bytes(self._buf[:take])
        del self._buf[:take]
        self._remaining -= take

        if self.on_data is not None:
            self.on_data(chunk)

        if self._remaining == 0:
            self.state = State.DATA_CR
        return bool(self._buf)

    def _handle_data_cr(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\r"):
            self.state = State.DATA_LF
        else:
            self._error(f"expected CR after chunk data, got 0x{b:02X}")
        return True

    def _handle_data_lf(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\n"):
            self.state = State.SIZE
        else:
            self._error(f"expected LF after CR following chunk data, got 0x{b:02X}")
        return True

    # ── TRAILER ───────────────────────────────────────────────────────

    def _handle_trailer(self) -> bool:
        idx_crlf = self._buf.find(b"\r\n")
        if idx_crlf == 0:
            del self._buf[:2]
            self.state = State.DONE
            if self.on_done is not None:
                self.on_done()
            return True
        if idx_crlf > 0:
            del self._buf[:idx_crlf + 2]
            return True

        idx_cr = self._buf.find(b"\r")
        if idx_cr == 0:
            del self._buf[:1]
            self.state = State.TRAILER_CR
            return True
        if idx_cr > 0:
            del self._buf[:idx_cr]
            return True

        del self._buf[:]
        return False

    def _handle_trailer_cr(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\n"):
            self.state = State.DONE
            if self.on_done is not None:
                self.on_done()
        else:
            self.state = State.TRAILER
        return True

    def _handle_trailer_lf(self) -> bool:
        if not self._buf:
            return False
        b = self._buf[0]
        del self._buf[:1]
        if b == ord(b"\n"):
            self.state = State.DONE
            if self.on_done is not None:
                self.on_done()
        else:
            self._error("expected LF in trailer termination")
        return True

    # ── helpers ───────────────────────────────────────────────────────

    def _check_size_line_limit(self) -> None:
        if len(self._size_line) > self.MAX_SIZE_LINE:
            self._error(
                f"size line length {len(self._size_line)} exceeds "
                f"limit {self.MAX_SIZE_LINE}"
            )

    def _error(self, msg: str) -> None:
        self.state = State.ERROR
        raise ChunkedParseError(msg)

    @property
    def done(self) -> bool:
        return self.state == State.DONE

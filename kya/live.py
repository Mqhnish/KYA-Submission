"""Read the mock bank's live event log for the dashboard's live mode.

The mock bank (`make mockbank`) appends every event of every session to one JSONL file (KYA_LIVE_LOG, default
data/live_sessions.jsonl). Client and server lines interleave and the browser posts in batches, so the file is not in
time order. LiveLog tails it: each refresh reads only the bytes added since the last one (whole lines only), groups
events by session and keeps them sorted by ts_ms (then seq). Lines that do not validate as kya.schema.Event are
skipped and counted.

Delivery is at least once: the browser resends a batch it has no acknowledgement for, so an event can be logged
twice. A repeated event_id is dropped (counted in `duplicates`). A bank-only event type (kya.schema.SERVER_EVENT_TYPES)
not marked source="server" is dropped too (counted in `rejected`): the bank refuses them on POST /events, and this
check keeps a forged line in the shared file from reaching the scorer.

Each session has a revision, an integer that goes up on every refresh that adds at least one new event to the
session, including a late event that sorts before earlier ones. It comes from one counter that never resets, so it
keeps increasing even when the log file is replaced. A score is cached and labelled by (session, revision), so a
display can tell which event set a score belongs to.

Both processes run on the same laptop and share the file, so nothing is forwarded over the network.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from pydantic import ValidationError

from kya.schema import SERVER_EVENT_TYPES, Event, sort_events

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LIVE_LOG = ROOT / "data" / "live_sessions.jsonl"


def live_log_path() -> Path:
    return Path(os.environ.get("KYA_LIVE_LOG") or DEFAULT_LIVE_LOG)


class LiveLog:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else live_log_path()
        self._offset = 0
        self._inode = None
        self._sessions: dict[str, list[Event]] = {}
        self._ids: dict[str, set[str]] = {}
        self._revision: dict[str, int] = {}
        self._dirty: set[str] = set()
        self.skipped = self.duplicates = self.rejected = 0
        self._counter = 0  # never reset, so a revision never repeats for a different event set
        self._lock = threading.Lock()

    def _reset(self) -> None:
        self._offset, self._sessions, self._ids, self._dirty = 0, {}, {}, set()
        self.skipped = self.duplicates = self.rejected = 0
        self._revision = {}

    def refresh(self) -> None:
        """Read whatever was appended since the last call. A truncated or replaced file is read again from the start."""
        with self._lock:
            try:
                st = self.path.stat()
            except FileNotFoundError:
                self._reset()
                self._inode = None
                return
            if st.st_ino != self._inode or st.st_size < self._offset:
                self._reset()
                self._inode = st.st_ino
            if st.st_size == self._offset:
                return
            with open(self.path, "rb") as fh:
                fh.seek(self._offset)
                chunk = fh.read(st.st_size - self._offset)
            end = chunk.rfind(b"\n")
            if end < 0:
                return  # a line is still being written
            self._offset += end + 1
            for raw in chunk[: end + 1].splitlines():
                if not raw.strip():
                    continue
                try:
                    ev = Event.model_validate(json.loads(raw))
                except (ValueError, ValidationError):
                    self.skipped += 1
                    continue
                if ev.type in SERVER_EVENT_TYPES and ev.source != "server":
                    self.rejected += 1
                    continue
                if ev.event_id is not None:
                    ids = self._ids.setdefault(ev.session_id, set())
                    if ev.event_id in ids:
                        self.duplicates += 1
                        continue
                    ids.add(ev.event_id)
                self._sessions.setdefault(ev.session_id, []).append(ev)
                self._dirty.add(ev.session_id)
            for sid in self._dirty:
                self._sessions[sid] = sort_events(self._sessions[sid])
                self._counter += 1
                self._revision[sid] = self._counter
            self._dirty.clear()

    def snapshot(self, session_id: str) -> tuple[int, list[Event]] | None:
        """(revision, events) read together, so the events always belong to the revision returned."""
        self.refresh()
        with self._lock:
            evs = self._sessions.get(session_id)
            if evs is None:
                return None
            return self._revision[session_id], list(evs)

    def events(self, session_id: str) -> list[Event] | None:
        snap = self.snapshot(session_id)
        return snap[1] if snap else None

    def recent(self, limit: int = 3) -> list[dict]:
        """The most recently active sessions, newest first, with what the dashboard shows in a leaf's title."""
        self.refresh()
        with self._lock:
            rows = []
            for sid, evs in self._sessions.items():
                tags = next((e.meta for e in evs if e.meta and e.meta.get("participant")), None) or {}
                agent = next((e.agent_id for e in evs if e.agent_id and e.source == "server"), None)  # the bank's header
                rows.append({"session_id": sid, "account_id": evs[0].account_id, "n_events": len(evs),
                             "first_ts_ms": evs[0].ts_ms, "last_ts_ms": evs[-1].ts_ms,
                             "participant": tags.get("participant"), "task": tags.get("task"), "agent_id": agent,
                             "ended": any(e.type == "logout" for e in evs),
                             "revision": self._revision[sid]})
        rows.sort(key=lambda r: r["last_ts_ms"], reverse=True)
        return rows[: max(1, limit)]

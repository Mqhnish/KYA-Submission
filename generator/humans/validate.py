"""Check recorded human sessions before they go into the dataset.

Reads the mock bank's event log (`data/live_sessions.jsonl` by default, or any JSONL in the `kya/schema.py` format),
groups events by session, and checks each session against the schema, the privacy rules and the recording protocol
in `generator/humans/README.md`.

Usage:
    python -m generator.humans.validate data/live_sessions.jsonl
    python -m generator.humans.validate --consented data/live_sessions.jsonl   # participant code required

Prints one line per session and exits 1 if any session has errors.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pydantic import ValidationError

from kya.schema import Event

# Keys that would mean typed content or personal data leaked into a session, at any depth. `meta` is free-form, so
# this is the check that keeps it clean.
FORBIDDEN_KEYS = {"key", "code", "value", "text", "password", "email", "phone", "name", "ip", "inner_text"}
PARTICIPANT_RE = re.compile(r"^P\d{2,3}$")
TASK_RE = re.compile(r"^T\d{1,2}$")
MIN_EVENTS = 20  # shorter sessions are almost certainly aborted


@dataclass
class SessionReport:
    session_id: str
    events: int = 0
    duration_s: float = 0.0
    participant: str | None = None
    task: str | None = None
    counts: Counter = field(default_factory=Counter)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _forbidden(obj: Any, path: str = "") -> list[str]:
    found = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_KEYS:
                found.append(f"{path}{k}")
            found += _forbidden(v, f"{path}{k}.")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += _forbidden(v, f"{path}{i}.")
    return found


def source_tags(events: list[dict]) -> tuple[str | None, str | None]:
    """Participant and task codes, from the `meta` of the session's client events (set by the logger from the URL)."""
    for ev in events:
        meta = ev.get("meta") or {}
        if isinstance(meta, dict) and meta.get("participant"):
            return str(meta["participant"]), (str(meta["task"]) if meta.get("task") else None)
    return None, None


def check_session(session_id: str, events: list[dict], consented: bool = False) -> SessionReport:
    """Validate one session. `events` may be in any order; they are checked in time order, as kya.schema reads them."""
    r = SessionReport(session_id=session_id, events=len(events))
    if not events:
        r.errors.append("no events")
        return r

    for i, ev in enumerate(events):
        r.counts[ev.get("type")] += 1
        try:
            Event.model_validate(ev)
        except ValidationError as e:
            first = e.errors()[0]
            loc = ".".join(str(x) for x in first["loc"]) or "event"
            r.errors.append(f"event {i} ({ev.get('type')}): {loc}: {first['msg']}")
        leaked = _forbidden(ev)
        if leaked:
            r.errors.append(f"event {i} ({ev.get('type')}): forbidden field(s) {', '.join(leaked)}")

    timed = sorted((ev for ev in events if isinstance(ev.get("ts_ms"), int)), key=lambda e: e["ts_ms"])
    if timed:
        r.duration_s = (timed[-1]["ts_ms"] - timed[0]["ts_ms"]) / 1000

    accounts = {ev.get("account_id") for ev in events}
    if len(accounts) > 1:
        r.errors.append(f"more than one account in the session: {', '.join(sorted(map(str, accounts)))}")

    views = [ev for ev in events if ev.get("type") == "page_view" and ev.get("source") == "client"]
    if not views:
        r.errors.append("no client page_view (the browser logger did not run, so there are no client attributes)")
    elif not all(ev.get("user_agent") and ev.get("viewport") for ev in views):
        r.errors.append("a client page_view is missing user_agent or viewport")
    if not any(ev.get("source") == "server" for ev in events):
        r.warnings.append("no server events (login, api_call, txn_*): was the server log kept?")

    r.participant, r.task = source_tags(events)
    if r.participant is None:
        (r.errors if consented else r.warnings).append("no participant code (open the bank with ?participant=P##)")
    elif not PARTICIPANT_RE.match(r.participant):
        r.errors.append(f"participant code {r.participant!r} is not of the form P07 or P107")
    if r.task is not None and not TASK_RE.match(r.task):
        r.errors.append(f"task code {r.task!r} is not of the form T1")

    if len(events) < MIN_EVENTS:
        r.warnings.append(f"only {len(events)} events; aborted session?")
    if any(ev.get("trusted") is False for ev in events):
        r.warnings.append("has untrusted (script-generated) input events; not a clean human session")
    if any(ev.get("webdriver_flag") is True for ev in events):
        r.warnings.append("navigator.webdriver was set; the browser was under automation")
    return r


def load_jsonl(paths: Iterable[Path]) -> tuple[dict[str, list[dict]], list[str]]:
    """Group events by session_id, dropping repeats of an event_id (a resent batch). Returns (sessions, parse errors)."""
    sessions: dict[str, list[dict]] = defaultdict(list)
    seen: set[tuple[str, str]] = set()
    errors = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError as e:
                    errors.append(f"{p}:{n}: bad JSON ({e.msg})")
                    continue
                if not isinstance(ev, dict):
                    errors.append(f"{p}:{n}: not a JSON object")
                    continue
                sid, eid = str(ev.get("session_id")), ev.get("event_id")
                if isinstance(eid, str):
                    if (sid, eid) in seen:
                        continue
                    seen.add((sid, eid))
                sessions[sid].append(ev)
    return dict(sessions), errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator.humans.validate", description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path, help="JSONL event logs")
    ap.add_argument("--consented", action="store_true", help="require a participant code on every session")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    sessions, parse_errors = load_jsonl(args.paths)
    for e in parse_errors:
        print("ERROR", e)
    bad = bool(parse_errors)
    for sid, evs in sessions.items():
        r = check_session(sid, evs, consented=args.consented)
        bad |= not r.ok
        kinds = " ".join(f"{k}={v}" for k, v in sorted(r.counts.items(), key=lambda kv: str(kv[0])))
        tag = f"{r.participant or '-'}/{r.task or '-'}"
        print(f"{'OK ' if r.ok else 'BAD'} {sid[:12]:12} {tag:9} {r.events:6} events {r.duration_s:7.1f}s  {kinds}")
        for e in r.errors[:10]:
            print("    error:", e)
        if len(r.errors) > 10:
            print(f"    ... {len(r.errors) - 10} more errors")
        for w in r.warnings[:5]:
            print("    warning:", w)
    print(f"{len(sessions)} session(s), {'errors found' if bad else 'all valid'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

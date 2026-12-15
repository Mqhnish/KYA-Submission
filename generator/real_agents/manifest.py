"""The run manifest: an append-only JSONL file, one "start" line written before each run and one "end" line after.

The start line holds the run's labels (task, condition, framework, model, account, agent id) and is written before
the agent is launched, so labels can never depend on what the run did. A run that crashes keeps its start line and
gets an end line with status "failed" (or none at all, if the harness itself died); `collect` drops it either way.
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_MANIFEST = Path("data/real_agents/manifest.jsonl")


def append(path: str | Path, record: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")


def load(path: str | Path) -> dict[str, dict]:
    """run_id -> {"start": {...}, "end": {...} or None}. Later lines for the same run and kind are errors."""
    runs: dict[str, dict] = {}
    p = Path(path)
    if not p.exists():
        return runs
    with open(p, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rid, kind = rec.get("run_id"), rec.get("record")
            if kind not in ("start", "end") or not rid:
                raise ValueError(f"{p}:{n}: needs run_id and record start/end")
            entry = runs.setdefault(rid, {"start": None, "end": None})
            if entry[kind] is not None:
                raise ValueError(f"{p}:{n}: second {kind} line for {rid}")
            if kind == "end" and entry["start"] is None:
                raise ValueError(f"{p}:{n}: end line for {rid} before its start line")
            entry[kind] = rec
    return runs

"""Turn consented recordings from the mock bank's log into labelled dataset sessions.

    python -m generator.humans.ingest data/live_sessions.jsonl [more logs ...]
        [--out data/recorded] [--assistive P07=screen_reader ...] [--exclude P12 ...]

Every session is checked with `validate.py --consented` first; sessions marked BAD are skipped and listed. The rest
are written to `<out>/sessions.jsonl` in the same `{"meta": ..., "events": [...]}` format as `data/sessions.jsonl`,
plus `<out>/participants.json` (participant code -> dataset account, mock-bank account, assistive tag, sessions).
Nothing here holds a name: the consent register stays on paper.

Account ids. The generator's simulated accounts and the mock bank's accounts are both `ACC0001` and up, so a recorded
session keeps its mock-bank account only in `meta.mock_account`. Its events get a dataset account of its own,
`HUM` plus the participant number (`P07` -> `HUM007`), one per participant. `make data` then gives each recorded
account the 90-day history of the simulated account with the same number, whose saved payees (`PAY0007A`, ...) are
the ones the mock bank shows, and puts each participant in the split persisted for them in
`generator/humans/assignments.json` (`python -m generator.humans.assign`). Ingest never chooses a split.

`--assistive P07=screen_reader` tags a participant's sessions as assistive (variant `assistive`), only when the
consent register says they agreed to it. `--exclude P12` drops a participant who asked for deletion.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

from kya.schema import Event, Session

from .validate import check_session, load_jsonl

GENERATOR_VERSION = "recorded/1"
ASSISTIVE_TOOLS = {"screen_reader", "switch_access", "voice_control", "magnifier", "other"}


def dataset_account(participant: str) -> str:
    """P07 -> HUM007, P107 -> HUM107."""
    m = re.fullmatch(r"P(\d{2,3})", participant)
    if not m:
        raise ValueError(f"not a participant code: {participant!r}")
    return f"HUM{int(m.group(1)):03d}"


def build_session(events: list[dict], participant: str, task: str | None, assistive: str | None) -> dict:
    """Relabel one validated recording: dataset account id, time order, labels in the generator's meta format."""
    mock_account = events[0]["account_id"]
    acc = dataset_account(participant)
    evs = sorted((dict(e, account_id=acc) for e in events), key=lambda e: (e["ts_ms"], -1 if e.get("seq") is None else e["seq"]))
    Session(events=[Event.model_validate(e) for e in evs])  # raises if the relabelled session is inconsistent
    txns = [e for e in evs if e["type"] == "txn_initiate"]
    meta: dict[str, Any] = {
        "session_id": evs[0]["session_id"], "account_id": acc,
        "agent_class": "human", "label": "legitimate", "is_fraud": False,
        "amount_inr": round(sum(float(e.get("amount_inr") or 0.0) for e in txns), 2), "txn_count": len(txns),
        "framework": "human_recorded", "variant": "assistive" if assistive else "standard",
        "hard_mode": False, "assistive": bool(assistive), "scenario": "benign_recorded", "holdout_config": False,
        "source": "consented_human", "mandate_status": "none", "mandate_profile": "none", "scope_violations": [],
        "gaming_tactic": None, "agent_id": None, "device_known": True,
        "n_events": len(evs), "duration_ms": evs[-1]["ts_ms"] - evs[0]["ts_ms"],
        "generator_version": GENERATOR_VERSION,
        "participant": participant, "task": task, "mock_account": mock_account, "assistive_tech": assistive,
    }
    return {"meta": meta, "events": evs}


def ingest(paths: Iterable[Path], assistive: dict[str, str] | None = None,
           exclude: Iterable[str] = ()) -> tuple[list[dict], dict[str, dict], list[str]]:
    """Returns (sessions, participants, problems). Problems are printable lines; their sessions are left out."""
    assistive, exclude = dict(assistive or {}), set(exclude)
    logs, problems = load_jsonl(paths)
    problems = [f"unreadable line: {p}" for p in problems]
    by_participant: dict[str, list[tuple[str | None, list[dict]]]] = {}
    for sid, evs in logs.items():
        r = check_session(sid, evs, consented=True)
        if not r.ok:
            problems.append(f"{sid[:12]} skipped: {r.errors[0]}")
            continue
        if r.participant in exclude:
            continue
        by_participant.setdefault(r.participant, []).append((r.task, evs))

    sessions, participants = [], {}
    for code in sorted(by_participant):
        recs = by_participant[code]
        mock = {evs[0]["account_id"] for _, evs in recs}
        if len(mock) > 1:
            problems.append(f"{code} skipped: sessions on more than one mock account ({', '.join(sorted(mock))}); "
                            "a participant must keep one account")
            continue
        built = sorted((build_session(evs, code, task, assistive.get(code)) for task, evs in recs),
                       key=lambda s: (s["events"][0]["ts_ms"], s["meta"]["session_id"]))
        sessions += built
        participants[code] = {"account_id": dataset_account(code), "mock_account": mock.pop(),
                              "assistive_tech": assistive.get(code), "sessions": len(built)}
    return sessions, participants, problems


def write(out_dir: str | Path, sessions: list[dict], participants: dict[str, dict]) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "sessions.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for s in sessions:
            fh.write(json.dumps(s, separators=(",", ":"), ensure_ascii=False) + "\n")
    (out / "participants.json").write_text(json.dumps(participants, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def load_recorded(recorded_dir: str | Path) -> tuple[list[dict], dict[str, dict]]:
    """What `write` produced, or ([], {}) when there are no recordings yet."""
    d = Path(recorded_dir)
    if not (d / "sessions.jsonl").exists():
        return [], {}
    with open(d / "sessions.jsonl", encoding="utf-8") as fh:
        sessions = [json.loads(line) for line in fh if line.strip()]
    participants = json.loads((d / "participants.json").read_text(encoding="utf-8"))
    return sessions, participants


def _pairs(values: list[str], what: str) -> dict[str, str]:
    out = {}
    for v in values:
        code, _, tool = v.partition("=")
        if not re.fullmatch(r"P\d{2,3}", code) or tool not in ASSISTIVE_TOOLS:
            raise SystemExit(f"--{what} {v!r}: expected P07=<{'|'.join(sorted(ASSISTIVE_TOOLS))}>")
        out[code] = tool
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator.humans.ingest", description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path, help="mock-bank event logs (JSONL)")
    ap.add_argument("--out", default="data/recorded", help="output folder (default data/recorded, git-ignored)")
    ap.add_argument("--assistive", action="append", default=[], metavar="P07=TOOL",
                    help="tag a participant as an assistive-technology user (only with their consent)")
    ap.add_argument("--exclude", action="append", default=[], metavar="P12", help="drop a participant's sessions")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    sessions, participants, problems = ingest(args.paths, _pairs(args.assistive, "assistive"), args.exclude)
    for p in problems:
        print("SKIP", p)
    write(args.out, sessions, participants)
    print(f"wrote {len(sessions)} session(s) from {len(participants)} participant(s) to {args.out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

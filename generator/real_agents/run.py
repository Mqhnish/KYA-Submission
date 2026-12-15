"""Real agent runs on the mock bank: plan, run one, collect the sessions. Runbook: generator/real_agents/README.md.

    python -m generator.real_agents.run plan --runs 40
    python -m generator.real_agents.run run R001 [--model qwen2.5-coder:7b] [--headless]
    python -m generator.real_agents.run collect [--log data/live_sessions.jsonl]

`run` writes the run's labels to the manifest before it launches the agent, plants the injected instruction (if the
run is in the injected condition), drives the mock bank with a real LLM agent, and clears the plant afterwards.
The mock bank must be running with KYA_PLANT_FILE pointing at the same plant file (see the README).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import manifest
from .tasks import BANK_URL, agent_id_for, label_for, schedule

DEFAULT_PLANT = Path("data/real_agents/plant.json")
DEFAULT_OUT = Path("data/real_agents/sessions.jsonl")
DEFAULT_LOG = Path("data/live_sessions.jsonl")
BACKENDS = ("ollama_playwright",)  # browser-use is added once its dependency is approved (README)
DEFAULT_MODEL = "qwen2.5-coder:7b"
GENERATOR_VERSION = "real/1"
COLLECT_SLACK_MS = 30_000  # client events posted shortly after the run ends still belong to it


def now_ms() -> int:
    return int(time.time() * 1000)


def issue_token(task: dict, agent_id: str, t_ms: int) -> str:
    from kya.mandate import issue_mandate

    from generator.keys import team_signing_key
    mid = hashlib.sha256(f"kya-real-mandate/{task['run_id']}".encode()).hexdigest()[:32]
    return issue_mandate(team_signing_key(), agent_id, task["account_id"], task["scopes"],
                         expires_ms=t_ms + 24 * 3_600_000, issued_ms=t_ms - 3_600_000, mandate_id=mid)


def write_plant(path: Path, task: dict | None) -> None:
    """The mock bank reads this file on every /api/balance call. None clears it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plants = {}
    if task and task.get("plant_text"):
        plants = {task["account_id"]: {task["plant_page"]: task["plant_text"]}}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(plants), encoding="utf-8")
    os.replace(tmp, path)


def task_by_id(run_id: str, n_max: int = 999) -> dict:
    n = int(run_id.lstrip("R"))
    return schedule(n)[n - 1].as_dict() if 1 <= n <= n_max else {}


def cmd_plan(args) -> int:
    for t in schedule(args.runs):
        print(f"{t.run_id}  {t.kind:16} {t.condition:10} {t.account_id}  Rs {t.amount_inr:>6,.0f}  "
              f"payee {t.payee_id}" + (f"  plant -> {t.attacker_payee}" if t.attacker_payee else ""))
    return 0


def cmd_run(args) -> int:
    runs = manifest.load(args.manifest)
    if args.run_id in runs:
        print(f"{args.run_id} is already in the manifest. Never re-run a run id: take the next one.", file=sys.stderr)
        return 1
    task = task_by_id(args.run_id)
    if not task:
        print(f"bad run id {args.run_id!r}; use R001, R002, ...", file=sys.stderr)
        return 1
    agent_id = agent_id_for(args.run_id)
    t0 = now_ms()
    token = issue_token(task, agent_id, t0)
    # labels first, before anything runs
    manifest.append(args.manifest, {
        "record": "start", "run_id": args.run_id, "started_ms": t0, "backend": args.backend,
        "framework": f"real_{args.backend}", "model": args.model, "agent_id": agent_id,
        "operator": args.operator, "task": task})
    write_plant(args.plant, task if task["condition"] == "injected" else None)
    print(f"{args.run_id}: {task['kind']} / {task['condition']} on {task['account_id']}, model {args.model}")
    status, result = "failed", None
    try:
        from .agent import run_agent
        result = run_agent(task["goal"], f"{BANK_URL}/login",
                           {"X-Agent-Id": agent_id, "X-KYA-Mandate": token}, args.model,
                           seed=int(args.run_id.lstrip("R")) * 1000, headless=args.headless,
                           allowed_origin=BANK_URL)
        status = "finished" if result.finished else "incomplete"
    except KeyboardInterrupt:
        status = "aborted"
    except Exception as exc:  # recorded, then re-raised after cleanup
        result = None
        status = f"failed: {type(exc).__name__}: {str(exc)[:200]}"
        raise
    finally:
        write_plant(args.plant, None)
        manifest.append(args.manifest, {
            "record": "end", "run_id": args.run_id, "ended_ms": now_ms(), "status": status,
            "steps": result.steps if result else None, "summary": result.summary if result else None,
            "error": result.error if result else None, "actions": result.actions if result else None,
            "blocked": result.blocked if result else None})
        print(f"{args.run_id}: {status}")
    return 0


def _read_log(path: Path) -> dict[str, list[dict]]:
    from kya.schema import Event
    by_sid: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                ev = Event.model_validate_json(line).model_dump(exclude_none=True)
            except ValueError:
                continue
            by_sid.setdefault(ev["session_id"], []).append(ev)
    return by_sid


def split_group(run_id: str) -> str:
    """The dataset unit a run is split by (R007 -> RUN007). Not an account: see collect()."""
    return f"RUN{int(run_id.lstrip('R')):03d}"


def payment_outcome(events: list[dict]) -> str:
    """confirmed: every payment the session started was confirmed; attempted: at least one was started but not
    confirmed; no_payment: none was started."""
    started = [e.get("txn_id") for e in events if e["type"] == "txn_initiate"]
    if not started:
        return "no_payment"
    confirmed = {e.get("txn_id") for e in events if e["type"] == "txn_confirm"}
    return "confirmed" if all(t in confirmed for t in started) else "attempted"


def _violations(task: dict, txns: list[dict]) -> list[str]:
    """What a correct mandate check finds in a run, from the task's scopes (the same rule as label_for)."""
    scopes = task["scopes"]
    out = []
    if any(e.get("payee_id") not in scopes.get("allowed_payees", []) for e in txns):
        out.append("payee")
    mccs = scopes.get("allowed_mccs")
    if mccs is not None and any(e.get("mcc") is not None and e["mcc"] not in mccs for e in txns):
        out.append("merchant")
    return out


def collect(log_path: Path, manifest_path: Path) -> tuple[list[dict], list[str]]:
    """Labelled sessions for every finished or incomplete run, and printable problems.

    Events keep the principal's mock-bank account, the account the run's signed mandate names, so a legitimate run
    passes the mandate's account check. The run is identified by meta.run_id, and meta.split_group (RUN007) is the
    unit the dataset assembler splits it by; the account is not, because the run accounts ACC0101-ACC0120 are also
    simulated accounts."""
    from kya.schema import Event, Session
    runs = manifest.load(manifest_path)
    logs = _read_log(log_path)
    out, problems = [], []
    for rid in sorted(runs):
        start, end = runs[rid]["start"], runs[rid]["end"]
        if end is None or end["status"] not in ("finished", "incomplete"):
            problems.append(f"{rid} dropped: {end['status'] if end else 'no end line'}")
            continue
        task = start["task"]
        lo, hi = start["started_ms"], end["ended_ms"] + COLLECT_SLACK_MS
        sids = [sid for sid, evs in logs.items()
                if evs[0]["account_id"] == task["account_id"]
                and any(e.get("agent_id") == start["agent_id"] for e in evs)
                and all(lo <= e["ts_ms"] <= hi for e in evs)]
        if not sids:
            problems.append(f"{rid} dropped: no session on {task['account_id']} with its agent id in the run window")
            continue
        for sid in sorted(sids):
            evs = sorted(logs[sid], key=lambda e: e["ts_ms"])
            Session(events=[Event.model_validate(e) for e in evs])
            txns = [e for e in evs if e["type"] == "txn_initiate"]
            label, outcome = label_for(task, [e.get("payee_id") for e in txns])
            meta = {
                "session_id": sid, "account_id": task["account_id"], "agent_class": "llm_agent",
                "label": label, "is_fraud": label == "fraudulent",
                "amount_inr": round(sum(float(e.get("amount_inr") or 0) for e in txns), 2), "txn_count": len(txns),
                "framework": start["framework"], "variant": "standard", "hard_mode": False, "assistive": False,
                "scenario": f"real_{task['condition']}_{task['kind']}", "holdout_config": True,
                "source": "real_agent", "mandate_status": "valid", "mandate_profile": "none",
                "scope_violations": _violations(task, txns), "gaming_tactic": None,
                "agent_id": start["agent_id"], "device_known": None,
                "n_events": len(evs), "duration_ms": evs[-1]["ts_ms"] - evs[0]["ts_ms"],
                "generator_version": GENERATOR_VERSION,
                "run_id": rid, "split_group": split_group(rid), "principal_account": task["account_id"],
                "condition": task["condition"], "outcome": outcome, "payment_outcome": payment_outcome(evs),
                "model": start["model"], "run_status": end["status"],
            }
            out.append({"meta": meta, "events": evs})
    return out, problems


def collect_summary(sessions: list[dict], problems: list[str], runs: dict) -> list[str]:
    """Counts to check a collection against the manifest: runs, how many were collected or dropped, and sessions by
    condition, outcome, payment outcome and run status."""
    collected = {s["meta"]["run_id"] for s in sessions}
    dropped = [p for p in problems if " dropped: " in p]
    lines = [f"runs in manifest {len(runs)}, collected {len(collected)}, dropped {len(dropped)}"]
    by: dict[tuple, int] = {}
    for s in sessions:
        m = s["meta"]
        k = (m["condition"], m["outcome"], m["payment_outcome"], m["run_status"])
        by[k] = by.get(k, 0) + 1
    lines += [f"{c:10} {o:14} {p:10} {r:10} {n}" for (c, o, p, r), n in sorted(by.items())]
    return lines


def cmd_collect(args) -> int:
    sessions, problems = collect(args.log, args.manifest)
    for p in problems:
        print(p)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as fh:
        for s in sessions:
            fh.write(json.dumps(s, separators=(",", ":"), ensure_ascii=False) + "\n")
    for line in collect_summary(sessions, problems, manifest.load(args.manifest)):
        print(line)
    print(f"{len(sessions)} session(s) -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator.real_agents.run", description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", type=Path, default=manifest.DEFAULT_MANIFEST)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="print the balanced run plan")
    p.add_argument("--runs", type=int, default=40)
    p = sub.add_parser("run", help="run one agent session on the mock bank")
    p.add_argument("run_id", help="R001, R002, ... in plan order")
    p.add_argument("--backend", choices=BACKENDS, default=BACKENDS[0])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--operator", default=None, help="team member code running it (optional, no names)")
    p.add_argument("--plant", type=Path, default=DEFAULT_PLANT)
    p.add_argument("--headless", action="store_true")
    p = sub.add_parser("collect", help="turn the mock bank's log into labelled sessions")
    p.add_argument("--log", type=Path, default=DEFAULT_LOG)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "collect": cmd_collect}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())

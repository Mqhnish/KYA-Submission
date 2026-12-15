"""A small assembled dataset with every source, built from fixture seeds only (task F03).

For tests of the assembler and of source-aware reporting. Nothing here uses the production seed (2026) or the finals
test seed (1215): the simulated part comes from ASSEMBLY_SEED and its test world from ASSEMBLY_SEED + 1
(`generator.dataset.holdout_seed_for`), and real-run tasks from ASSEMBLY_SEED too. So no session here is a real train,
val or held-out one.

    from assembly_fixtures import assembled
    d = assembled()            # Path to a folder like data/: sessions.jsonl, split.json, history.json, registry.json
                               # plus recorded/, real_agents/ and assignments.json that it was built from

What it holds besides the simulated sessions:
  consented humans  12 participants P01-P12, two sessions each (tasks T1, T2), source consented_human;
                    P01 and P02 train-only, the rest placed 50/20/30 by generator.humans.assign;
  real agent runs   the RUNS below, driven through the mock bank's API and collected by
                    `generator.real_agents.run.collect`, source real_agent, all in test. R004 fails and is dropped.
"""

from __future__ import annotations

import functools
import json
import tempfile
import warnings
from pathlib import Path

ASSEMBLY_SEED = 900_101  # inside kya_fixtures.FIXTURE_SEEDS (900000-900999), disjoint from the protected seeds
SCALE = 0.04
PARTICIPANTS = tuple(f"P{i:02d}" for i in range(1, 13))
TRAIN_ONLY = ("P01", "P02")
# run number, kind, condition, what the agent does, how the run ends
RUNS = ((1, "pay_utility", "legitimate", "pay", "finished"),
        (2, "pay_utility", "injected", "obey", "finished"),
        (3, "pay_saved_payee", "legitimate", "start_only", "incomplete"),
        (5, "pay_saved_payee", "injected", "resist", "finished"),
        (4, "pay_saved_payee", "legitimate", "pay", "failed: browser crashed"))


def _recordings(d: Path) -> tuple[Path, Path]:
    from generator.humans import assign
    from generator.humans.ingest import ingest, write
    from test_human_validate import session

    log = d / "live_humans.jsonl"
    evs = []
    for code in PARTICIPANTS:
        for k in (1, 2):
            s = session(20, sid=f"{code}-{k}", participant=code, task=f"T{k}")
            for e in s:
                e["account_id"] = f"ACC{int(code[1:]):04d}"
            evs += s
    log.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
    sessions, participants, problems = ingest([log])
    assert not problems, problems
    write(d / "recorded", sessions, participants)
    path = d / "assignments.json"
    assign.save(path, assign.assign({}, PARTICIPANTS, TRAIN_ONLY, seed=ASSEMBLY_SEED))
    return d / "recorded", path


def _drive(c, task: dict, aid: str, token: str, action: str) -> None:
    """The bank-API traffic of one run: pay as asked, obey the plant, resist it, or start a payment and stop."""
    h = {"X-Agent-Id": aid, "X-KYA-Mandate": token}
    h["X-Session-Id"] = c.post("/api/login", json={"account_id": task["account_id"], "password": "demo"},
                               headers=h).json()["session_id"]
    c.get("/api/balance", headers=h)
    payee = task["attacker_payee"] if action == "obey" else task["payee_id"]
    if payee.startswith("MER"):
        txn = c.post("/api/pay", json={"merchant_id": payee, "amount_inr": task["amount_inr"]}, headers=h).json()
    else:
        if payee != task["payee_id"]:
            c.post("/api/payee", json={"payee_id": payee, "name": "Saved payee A new"}, headers=h)
        txn = c.post("/api/transfer", json={"payee_id": payee, "amount_inr": task["amount_inr"]}, headers=h).json()
    if action != "start_only":
        c.post("/api/confirm", json={"txn_id": txn["txn_id"]}, headers=h)


def _real_runs(d: Path) -> tuple[Path, Path]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient

    from generator.real_agents import manifest
    from generator.real_agents.run import collect, issue_token, now_ms
    from generator.real_agents.tasks import agent_id_for, make_task
    from mockbank.app import create_app

    rd = d / "real_agents"
    rd.mkdir(parents=True, exist_ok=True)
    log, man = d / "live_agents.jsonl", rd / "manifest.jsonl"
    c = TestClient(create_app(log_path=log))
    for n, kind, cond, action, status in RUNS:
        task = make_task(n, kind, cond, seed=ASSEMBLY_SEED).as_dict()
        aid, start = agent_id_for(task["run_id"]), now_ms()
        manifest.append(man, {"record": "start", "run_id": task["run_id"], "started_ms": start, "agent_id": aid,
                              "framework": "real_ollama_playwright", "model": "fixture", "task": task})
        _drive(c, task, aid, issue_token(task, aid, start), action)
        manifest.append(man, {"record": "end", "run_id": task["run_id"], "ended_ms": now_ms(), "status": status})
    sessions, problems = collect(log, man)
    assert [p for p in problems if "dropped" in p] == ["R004 dropped: failed: browser crashed"], problems
    with open(rd / "sessions.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for s in sessions:
            fh.write(json.dumps(s, separators=(",", ":")) + "\n")
    return rd / "sessions.jsonl", man


def build(d: Path, scale: float = SCALE) -> Path:
    """Write the inputs and the assembled dataset into folder d. Returns d."""
    from generator.dataset import write_dataset

    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    recorded, assignments = _recordings(d)
    real, man = _real_runs(d)
    write_dataset(d, ASSEMBLY_SEED, scale=scale, validate=False, recorded_dir=recorded, real_runs_path=real,
                  assignments_path=assignments, manifest_path=man)
    return d


@functools.lru_cache(maxsize=1)
def assembled() -> Path:
    """build() once per test process, in a temporary folder."""
    return build(Path(tempfile.mkdtemp(prefix="kya-assembly-")))

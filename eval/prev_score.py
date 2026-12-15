"""`make prevscore`: the earlier scorer's outputs on the test sessions that are identical in both simulator versions.

The mandate-profile work changed the simulator (new mandate tokens, a bank ledger, two new held-out attacks), so the
earlier scorer's published test numbers describe different sessions and cannot be compared with this round's. This
script finds the sessions that did not change and scores only those with the earlier scorer, in its own checkout:

  1. ``git worktree add --detach`` of PREV_COMMIT (the last commit before the mandate-profile work) into a temporary
     directory;
  2. in that checkout, with this repo's venv: ``python -m generator`` (its data) and ``python -m kya.model`` (its
     scorer, retrained from its own train and val splits with its own defaults);
  3. test sessions count as identical when the session id, every event, the label fields (agent class, fraud label,
     scenario, framework, amount) and the account's history record (every key the earlier history has) are equal in
     both versions;
  4. the earlier scorer scores those sessions through its own ``KYAModel.score()``; as a check that the retrained
     scorer is the published one, it also scores its whole test split and reports cost per 1,000 and fraud allowed;
  5. writes eval/prev_scorer_identical.json (session id -> class, action, trust, p_fraud) and removes the worktree.

It never loads this round's scorer. `make eval` reads the file and puts the comparison next to its own outputs, so
the current scorer still scores the test split once.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "eval" / "prev_scorer_identical.json"
PREV_COMMIT = "b47e107"  # last commit before d8c6127 (mandate profiles); its scorer is the Round 2 final scorer
LABEL_KEYS = ("agent_class", "is_fraud", "scenario", "framework", "variant", "amount_inr", "hard_mode", "assistive")

OLD_SCORER = r"""
import json, sys
from pathlib import Path
import numpy as np
from generator import load_sessions, load_split
from kya.model import KYAModel
from eval.metrics import cost_summary
ids = set(json.loads(Path(sys.argv[1]).read_text())["ids"])
split = sys.argv[2]
m = KYAModel.load("models/kya_model.joblib")
sp = load_split("data/split.json")
out, acts, fraud, amts = {}, [], [], []
for meta, ev in load_sessions("data/sessions.jsonl"):
    if sp[meta["session_id"]] != split:
        continue
    r, d = m.score(ev, details=True)
    acts.append(r.action); fraud.append(bool(meta["is_fraud"])); amts.append(float(meta["amount_inr"]))
    if meta["session_id"] in ids:
        out[meta["session_id"]] = {"agent_class": r.agent_class, "action": r.action, "trust_score": r.trust_score,
                                   "p_fraud": round(float(d["p_fraud"]), 6)}
c = cost_summary(acts, np.array(fraud), np.array(amts))
check = {"sessions": len(acts), "per_1000_sessions_inr": c["per_1000_sessions_inr"],
         "fraud_allowed": int(sum(1 for a, f in zip(acts, fraud) if f and a == "allow")),
         "legit_step_up_rate": c["legit_step_up_rate"],
         "data_fingerprint": m.info.get("data_fingerprint"), "risk_calibration": m.info.get("risk_calibration")}
Path(sys.argv[3]).write_text(json.dumps({"sessions": out, "full_split_check": check}))
"""


def _run(cmd: list[str], cwd: Path, env: dict) -> None:
    print("+", " ".join(cmd), f"(in {cwd})", flush=True)
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def _load(data_dir: Path):
    sys.path.insert(0, str(ROOT))
    from generator import load_sessions, load_split

    sp = load_split(data_dir / "split.json")
    hist = json.loads((data_dir / "history.json").read_text(encoding="utf-8"))
    sessions = {m["session_id"]: (m, ev) for m, ev in load_sessions(data_dir / "sessions.jsonl")}
    return sp, hist, sessions


def identical_ids(old_dir: Path, new_dir: Path, split: str) -> tuple[list[str], dict]:
    old_sp, old_hist, old_s = _load(old_dir)
    new_sp, new_hist, new_s = _load(new_dir)
    stats = {"old_split_sessions": sum(1 for v in old_sp.values() if v == split),
             "new_split_sessions": sum(1 for v in new_sp.values() if v == split),
             "missing_in_new": 0, "events_differ": 0, "labels_differ": 0, "history_differs": 0}
    ids = []
    for sid, (om, oev) in old_s.items():
        if old_sp.get(sid) != split:
            continue
        if sid not in new_s or new_sp.get(sid) != split:
            stats["missing_in_new"] += 1
            continue
        nm, nev = new_s[sid]
        if oev != nev:
            stats["events_differ"] += 1
            continue
        if any(om.get(k) != nm.get(k) for k in LABEL_KEYS):
            stats["labels_differ"] += 1
            continue
        oh, nh = old_hist.get(om["account_id"]), new_hist.get(om["account_id"])
        if (oh is None) != (nh is None) or (oh is not None and any(oh.get(k) != nh.get(k) for k in oh)):
            stats["history_differs"] += 1
            continue
        ids.append(sid)
    stats["identical"] = len(ids)
    return sorted(ids), stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m eval.prev_score", description=__doc__.split("\n\n")[0])
    ap.add_argument("--commit", default=PREV_COMMIT)
    ap.add_argument("--split", default="test", help="split to compare (test for the report; val to try it out)")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)

    sys.path.insert(0, str(ROOT))
    from kya.model import data_fingerprint

    new_dir = ROOT / "data"
    py = str(ROOT / ".venv" / "bin" / "python")
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    tmp = Path(tempfile.mkdtemp(prefix="kya-prev-"))
    work = tmp / "prev"
    _run(["git", "worktree", "add", "--detach", str(work), args.commit], ROOT, env)
    try:
        _run([py, "-m", "generator"], work, env)
        _run([py, "-m", "kya.model"], work, env)
        ids, stats = identical_ids(work / "data", new_dir, args.split)
        print(f"identical {args.split} sessions: {stats}", flush=True)
        (tmp / "ids.json").write_text(json.dumps({"ids": ids}), encoding="utf-8")
        script = tmp / "old_scorer.py"
        script.write_text(OLD_SCORER, encoding="utf-8")
        _run([py, str(script), str(tmp / "ids.json"), args.split, str(tmp / "old.json")], work,
             {**env, "PYTHONPATH": str(work)})
        old = json.loads((tmp / "old.json").read_text(encoding="utf-8"))
        commit = subprocess.run(["git", "rev-parse", "--short", args.commit], cwd=ROOT, capture_output=True,
                                text=True, check=True).stdout.strip()
        out = {
            "commit": commit, "split": args.split,
            "old_fingerprint": data_fingerprint(work / "data"), "new_fingerprint": data_fingerprint(new_dir),
            "criteria": "same session id, events, label fields and account history record",
            "identity_stats": stats, "old_full_test_check": old["full_split_check"], "sessions": old["sessions"],
        }
        Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.out}: {len(old['sessions'])} sessions; earlier scorer on its whole {args.split} split: "
              f"{old['full_split_check']}", flush=True)
    finally:
        subprocess.run(["git", "worktree", "remove", "--force", str(work)], cwd=ROOT, check=False)


if __name__ == "__main__":
    main()

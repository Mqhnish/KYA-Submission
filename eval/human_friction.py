"""Predeclared participant-grouped comparison for the supplemental human-friction experiment."""
from __future__ import annotations

import argparse
import json
import math
import mmap
import random
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from eval.dev_select import build_dev_dataset
from eval.metrics import cost_summary
from eval.run import batch_actions
from generator.humans.kit import card_details
from kya import model
from kya.features import MIN_HISTORY_STD

OPTIONS = {"reference": {}, "A5": {"recorded_weight": 5}, "A10": {"recorded_weight": 10},
           "A20": {"recorded_weight": 20}, "B": {"balance_calibration": True}, "C": {}}
RANGES = ((200, 8001, 50), (300, 5001, 50), (150, 4001, 10))


def export_dev(source: Path, dest: Path):
    """Copy only development records from the generator's compact JSONL, before decoding events."""
    manifest = json.loads((source / "split.json").read_text())
    allowed = set(manifest["sessions"]["train"] + manifest["sessions"]["val"])
    accounts = set(manifest["accounts"]["train"] + manifest["accounts"]["val"])
    if allowed.intersection(manifest["sessions"].get("test", [])):
        raise ValueError("split overlap")
    for key in ("accounts", "sessions", "counts"):
        manifest[key].pop("test", None)
    manifest["recorded_participants"] = {p: s for p, s in manifest["recorded_participants"].items()
                                         if s in ("train", "val")}
    manifest.pop("real_agent_runs", None)
    dest.mkdir(parents=True)
    with (source / "sessions.jsonl").open("rb") as fh, (dest / "sessions.jsonl").open("xb") as out:
        with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            start = 0
            while start < len(buf):
                match = re.match(rb'\{"meta":\{"session_id":"([^"]+)"', buf[start:start + 90])
                end = buf.find(b"\n", start) + 1
                if not match or not end:
                    raise ValueError("expected generator JSONL with a leading session ID")
                sid = match[1].decode()
                if sid in allowed:
                    out.write(buf[start:end])
                    allowed.remove(sid)
                start = end
    if allowed:
        raise ValueError("incomplete development export")
    history = json.loads((source / "history.json").read_text())
    (dest / "history.json").write_text(json.dumps({k: v for k, v in history.items() if k in accounts}))
    shutil.copyfile(source / "registry.json", dest / "registry.json")
    (dest / "split.json").write_text(json.dumps(manifest))


def card_audit(participants, histories):
    z = []
    missing = 0
    for code in participants:
        history = histories.get(f"HUM{int(code[1:]):03d}")
        if history is None:
            continue
        card = card_details(code)
        missing += card["saved_payee"] not in history.known_payees
        for task in ("t2_amount", "t3_amount", "t4_amount"):
            z.append((math.log1p(card[task]) - history.mean_log_amount) / max(history.std_log_amount, MIN_HISTORY_STD))
    return {"payments": len(z), "above_three": sum(v > 3 for v in z), "missing_saved_payees": missing}


def card_history(history, participants):
    """Apply only in a separate C bundle. No current-session data or individual card values are used."""
    for code in participants:
        account = f"HUM{int(code[1:]):03d}"
        rng = random.Random(f"kya-card-history/{account}")
        for i, transaction in enumerate(history[account]["transactions"]):
            transaction["amount_inr"] = float(rng.randrange(*RANGES[i % len(RANGES)]))


def folds(metas):
    recorded = np.array([i for i, m in enumerate(metas) if m["source"] == "consented_human"], dtype=int)
    groups = [metas[i]["participant"] for i in recorded]
    for _, held in GroupKFold(5).split(recorded, groups=groups):
        yield recorded[held]


def select(rows):
    base = rows["reference"]
    eligible = [name for name in OPTIONS if name in rows and
                rows[name]["fraud_allowed"] <= base["fraud_allowed"] and
                rows[name]["cost"] <= base["cost"]]
    return min(eligible, key=lambda name: rows[name]["cv_non_allow"])


def fit(name, spec, data, matrix, metas, split, histories, key, held=()):
    keep = np.ones(len(metas), dtype=bool)
    keep[list(held)] = False
    return model.train(matrix[keep], [m for i, m in enumerate(metas) if keep[i]], split,
                       histories=histories, mandate_key=key, ledgers=model.load_ledgers(data / "history.json"),
                       registry=model.load_registry(data / "registry.json"), fixed_spec=spec,
                       log=lambda *_: None, **OPTIONS[name])


def evaluate(name, spec, data, dev):
    matrix, metas, split, *_ = dev
    cv = Counter()
    for held in folds(metas):
        fitted = fit(name, spec, data, *dev, held=held)
        actions, _, _ = batch_actions(fitted, matrix[held], [metas[i] for i in held])
        cv.update(actions)
    fitted = fit(name, spec, data, *dev)
    idx = [i for i, m in enumerate(metas) if split[m["session_id"]] == "val"]
    val = [metas[i] for i in idx]
    actions, _, _ = batch_actions(fitted, matrix[idx], val)
    cost = cost_summary(actions, [m["is_fraud"] for m in val], [m["amount_inr"] for m in val])
    agents = Counter(a for a, m in zip(actions, val) if m["source"] == "real_agent")
    humans = Counter(a for a, m in zip(actions, val) if m["source"] == "consented_human")
    return {"cv": dict(cv), "cv_non_allow": cv.total() - cv["allow"], "cost": cost["per_1000_sessions_inr"],
            "fraud_allowed": cost["fraud_allowed"], "agents": dict(agents), "humans": dict(humans)}


def compare(data, spec):
    manifest = json.loads((data / "split.json").read_text())
    if manifest["sessions"].get("test") or "test" in manifest["recorded_participants"].values():
        raise ValueError("Use an isolated development export without test sessions")
    dev = build_dev_dataset(data)
    participants = manifest["recorded_participants"]
    audit = card_audit(participants, dev[3])
    print("Task card audit", audit, flush=True)
    rows = {}
    for name in OPTIONS:
        candidate_data, candidate_dev = data, dev
        if name == "C":
            if not audit["payments"] or audit["above_three"] / audit["payments"] < 0.05:
                continue
            history = json.loads((data / "history.json").read_text())
            card_history(history, participants)
            candidate_data = data / "card-history"
            candidate_data.mkdir(exist_ok=True)
            for file in ("sessions.jsonl", "registry.json", "split.json"):
                link = candidate_data / file
                if not link.exists():
                    link.symlink_to((data / file).resolve())
                elif not link.samefile(data / file):
                    raise ValueError("unexpected input in card-history directory")
            (candidate_data / "history.json").write_text(json.dumps(history))
            candidate_dev = build_dev_dataset(candidate_data)
        rows[name] = evaluate(name, spec, candidate_data, candidate_dev)
        print(name, rows[name], flush=True)
    return {"audit": audit, "rows": rows, "winner": select(rows)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="development-only bundle")
    parser.add_argument("--export-from", type=Path, help="create a new --data directory from this bundle")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a new output file to preserve prior results")
    if args.export_from:
        export_dev(args.export_from, args.data)
    spec = json.loads(Path(__file__).with_name("fit-spec.json").read_text())["model"]
    result = compare(args.data, spec)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print("Selected", result["winner"])


if __name__ == "__main__":
    main()

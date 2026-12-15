"""Development-only comparison of the session behaviour features (train and validation sessions; test is never read).

    .venv/bin/python -m eval.dev_behaviour        # or: make devbehaviour
    writes eval/dev_behaviour.json

Folds, views and the selection rule are those of eval/dev_folds.py. The candidates, the extra check on recorded human
sessions and the rejection rule were registered in report/DEV-SELECTION.md ("Session behaviour features") first.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from eval.dev_folds import account_groups, fold_masks, heldout_frameworks, select, summarise, view_metrics
from eval.dev_select import build_dev_dataset
from kya.features import BEHAVIOUR_NAMES, feature_names
from kya.model import CLASSES, DATA_DIR, calibrate_classes, data_fingerprint, fit_stage1, rule_class_onehot

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "eval" / "dev_behaviour.json"
CANDIDATES = {"reference": (), **{n: (n,) for n in BEHAVIOUR_NAMES}, "all_three": BEHAVIOUR_NAMES}
METHODS = tuple(CANDIDATES) + ("rule_classifier",)


def predict(X, metas, groups, heldout, log=print) -> dict:
    """Predicted class index for every session under every candidate, for one view (heldout=None: in-distribution)."""
    names = feature_names(behaviour=True)
    y = np.array([CLASSES.index(m["agent_class"]) for m in metas])
    accounts = np.array([m["account_id"] for m in metas])
    pred = {m: np.full(len(metas), -1) for m in METHODS}
    for k, tr, va, ev in fold_masks(metas, groups, heldout):
        for method, extra in CANDIDATES.items():
            cols = [i for i, n in enumerate(names) if n not in BEHAVIOUR_NAMES or n in extra]
            s1 = fit_stage1(X[:, cols], [names[i] for i in cols], y, accounts, tr, va, oof=False, log=lambda s: None)
            pred[method][ev] = calibrate_classes(s1["cal1"], s1["stage1"].predict_proba(X[ev][:, cols])).argmax(axis=1)
        pred["rule_classifier"][ev] = rule_class_onehot(X[ev]).argmax(axis=1)
        log(f"  {heldout or 'in-distribution'}: account group {k} done")
    assert all((p >= 0).all() for p in pred.values()), "every session must be evaluated once"
    return pred


def run(data_dir: str | Path, out_json: str | Path | None = OUT_JSON, log=print) -> dict:
    X, metas, split_of, _, _ = build_dev_dataset(data_dir, behaviour=True)
    frameworks, groups = heldout_frameworks(metas), account_groups(metas)
    recorded = np.array([m.get("source") == "consented_human" for m in metas])
    views, as_human = {}, {m: {} for m in METHODS}
    for f in [None] + frameworks:
        pred = predict(X, metas, groups, f, log)
        views[f or "in_distribution"] = {m: view_metrics(pred[m], metas, f) for m in METHODS}
        for m in METHODS:
            as_human[m][f or "in_distribution"] = int((pred[m][recorded] == CLASSES.index("human")).sum())
    summary = summarise(views, frameworks, methods=METHODS)
    for m in METHODS:
        summary[m]["recorded_as_human_indist"] = as_human[m]["in_distribution"]
        summary[m]["recorded_as_human_lofo_sum"] = sum(as_human[m][f] for f in frameworks)
    selection = select(summary)
    for m, why in selection["why_not"].items():
        for key in ("recorded_as_human_indist", "recorded_as_human_lofo_sum"):
            if summary[m][key] < summary["reference"][key]:
                why.append(f"{key} {summary[m][key]} < reference {summary['reference'][key]}")
    selection["qualifiers"] = [m for m in selection["qualifiers"]
                               if m != "rule_classifier" and not selection["why_not"][m]]
    coverage = {n: {c: round(float(np.mean(X[[m["agent_class"] == c for m in metas], i] > -1)), 4) for c in CLASSES}
                for i, n in enumerate(feature_names(behaviour=True)) if n in BEHAVIOUR_NAMES}
    out = {"data_fingerprint": data_fingerprint(data_dir),
           "sessions": dict(Counter(split_of[m["session_id"]] for m in metas)),
           "recorded_sessions": int(recorded.sum()), "frameworks": frameworks, "observed_share": coverage,
           "summary": summary, "selection": selection, "views": views}
    if out_json is not None:
        Path(out_json).write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    log(json.dumps({k: out[k] for k in ("sessions", "observed_share", "summary", "selection")}, indent=1, default=float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DATA_DIR / "dev", help="development bundle (train and val only)")
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()
    run(args.data, args.out_json)


if __name__ == "__main__":
    main()

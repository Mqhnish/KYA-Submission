"""`make finalcompare`: the reference scorer and the frozen candidate on identical held-out test sessions.

Final-evaluation step fixed in report/DEV-SELECTION.md ("Frozen before final evaluation"). Both configurations are
trained from train and val only (same data, same seed) and saved under models/ (git-ignored). Each is then scored on
the same test sessions by eval.run.run (the KYAModel.score() path behind POST /score), without ablations. The
summary goes to eval/final_compare.json; each scorer's full results go next to its model.
"""

from __future__ import annotations

import json
from pathlib import Path

from eval.run import run
from kya.model import DATA_DIR, KYAModel, data_fingerprint, train_from_data

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
OUT_JSON = ROOT / "eval" / "final_compare.json"

#: name -> (stage-1 class method, stage-2 risk calibration); frozen in report/DEV-SELECTION.md
CONFIGS = {
    "reference": ("reference", "platt_val"),
    "candidate": ("reference", "beta_pooled"),
}


def summary(r: dict) -> dict:
    """The before/after measures from one eval.run.run result."""
    k = r["policies"]["kya"]
    cost = k["all_test"]["cost"]
    counts = r["dataset"]["split_counts"]["test"]
    n_legit = counts["sessions"] - counts["fraud"]
    step, non, block = (round(cost[f] * n_legit) for f in ("legit_step_up_rate", "legit_non_allow_rate",
                                                             "legit_block_rate"))
    a = r["assistive"]
    fa = r["diagnostics"]["fraud_allowed"]
    return {
        "test_sessions": counts["sessions"], "legit_sessions": n_legit, "fraud_sessions": counts["fraud"],
        "cost_per_1000_inr": cost["per_1000_sessions_inr"], "cost_total_inr": cost["total_inr"],
        "fraud_loss_inr": cost["fraud_loss_inr"], "legit_friction_inr": cost["friction_inr"],
        "fraud_allowed": fa["n"], "fraud_allowed_inr_at_risk": fa["amount_inr"],
        "fraud_allowed_zero_amount": fa["zero_amount"],
        "legit_step_up": step, "legit_hold": non - step - block, "legit_block": block, "legit_non_allow": non,
        "legit_step_up_rate": cost["legit_step_up_rate"], "legit_non_allow_rate": cost["legit_non_allow_rate"],
        "action_counts": cost["action_counts"],
        "macro_f1_all_test": k["all_test"]["class"]["macro_f1"],
        "macro_f1_unseen_frameworks": k["unseen_frameworks"]["class"]["macro_f1"],
        "rule_classifier_macro_f1_unseen_frameworks": r["policies"]["rule_policy"]["unseen_frameworks"]["class"][
            "macro_f1"],
        "fraud_roc_auc": k["all_test"]["fraud"]["roc_auc"],
        "assistive_n": a["n"], "assistive_non_allow": round(a["non_allow_rate"] * a["n"]),
        "assistive_block": round(a["block_rate"] * a["n"]),
        "reasons_with": r["reasons"]["with_reasons"], "reasons_decisions": r["reasons"]["decisions"],
        "reasons_share": r["reasons"]["share"],
        "p50_ms": r["latency"]["score_full_session"]["p50_ms"], "p95_ms": r["latency"]["score_full_session"]["p95_ms"],
        "latency_runs": r["latency"]["score_full_session"]["runs"],
        "risk_floor": r["model"]["risk_floor"], "calibration": r["model"]["calibration"],
    }


def targets(ref: dict, cand: dict) -> dict:
    return {
        "legit_step_up_at_most_5pct": cand["legit_step_up_rate"] <= 0.05,
        "cost_not_worse": cand["cost_per_1000_inr"] <= ref["cost_per_1000_inr"],
        "fraud_allowed_not_worse": (cand["fraud_allowed"] <= ref["fraud_allowed"]
                                    and cand["fraud_allowed_inr_at_risk"] <= ref["fraud_allowed_inr_at_risk"]),
        "p95_under_100ms": cand["p95_ms"] < 100.0,
        "reasons_100pct": cand["reasons_with"] == cand["reasons_decisions"],
    }


def main(data_dir: Path = DATA_DIR, out_json: Path = OUT_JSON) -> dict:
    fp = data_fingerprint(data_dir)
    out = {"data_fingerprint": fp, "configs": {n: {"class_method": c, "risk_calibration": k}
                                               for n, (c, k) in CONFIGS.items()}, "results": {}}
    for name, (class_method, calibration) in CONFIGS.items():
        path = MODELS / f"final_{name}.joblib"
        model = KYAModel.load(path) if path.exists() else None
        if (model is None or model.info.get("data_fingerprint") != fp
                or model.info.get("risk_calibration", "platt_val") != calibration):
            train_from_data(data_dir, path, risk_calibration=calibration, class_method=class_method)
        r = run(data_dir, path, MODELS / f"final_{name}_results.json", MODELS / f"final_{name}_RESULTS.md",
                samples_path=None, ablations={})
        out["results"][name] = summary(r)
    out["targets_candidate"] = targets(out["results"]["reference"], out["results"]["candidate"])
    Path(out_json).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    ref, cand = out["results"]["reference"], out["results"]["candidate"]
    print(f"{'measure':40s} {'reference':>14s} {'candidate':>14s}")
    for key in ref:
        if not isinstance(ref[key], (dict, str)):
            print(f"{key:40s} {ref[key]!s:>14.10} {cand[key]!s:>14.10}")
    print(json.dumps(out["targets_candidate"]))
    return out


if __name__ == "__main__":
    main()

"""Development-only full-pipeline cross-fitting (train and validation splits; the test split is never read).

    .venv/bin/python -m eval.dev_crossfit          # or: make devcrossfit
    writes eval/dev_crossfit.json

Why. The development views in eval/dev_select.py (val_cv, train_oof_cv) refit only the stage-2 calibrator per fold.
Stage 1 and stage 2 are fitted on all of train, both hyperparameter grids and the stage-1 isotonic calibration use
all of val, and the train out-of-fold stage-2 scores sit on stage-1 inputs from models that saw the other train
folds. So a val or train session's estimate there depends, through fitting and selection, on that session's own
account. Those views are calibration-only cross-validation, not an end-to-end estimate.

What this does. Train and val accounts are pooled and cut into OUTER_FOLDS account groups (GroupKFold by
account_id). For each group k the whole scorer is refitted by kya.model.train on the other accounts only, keeping
each session's original train/val label as its inner role:
  * inner train (outer-training accounts labelled train): stage-1 and stage-2 fits, stage-1 out-of-fold inputs and
    the pooled calibrator's out-of-fold stage-2 scores;
  * inner val (outer-training accounts labelled val): both hyperparameter grids, the stage-1 isotonic calibration,
    the stage-2 calibrator (with inner-train out-of-fold scores for *_pooled) and the risk-floor choice.
Only then are group k's sessions scored. No component used for group k is fitted, tuned or calibrated on any
session of a group-k account. Every development session is scored exactly once. Fold roles are recorded as account
sets with their hashes, and their disjointness is asserted before any fit.

This module estimates; it selects nothing and changes no default. Experiments that use it are pre-registered in
report/DEV-SELECTION.md before they run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eval.dev_select import build_dev_dataset, calibrated, operating_point, reliability
from eval.metrics import class_metrics
from kya.model import (CLASSES, DATA_DIR, DEFAULT_RISK_CALIBRATION, GRID, P_FLOOR, REFERENCE_RISK_CALIBRATION,
                       RISK_CALIBRATIONS, data_fingerprint, train)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "eval" / "dev_crossfit.json"
OUTER_FOLDS = 5
ROLES = ("stage_fit", "tune_and_calibrate", "evaluate")
CALIBRATIONS = (DEFAULT_RISK_CALIBRATION, REFERENCE_RISK_CALIBRATION)


def outer_folds(metas: list[dict], k: int = OUTER_FOLDS) -> np.ndarray:
    """Outer account group (0..k-1) of every development session; groups share no account."""
    from sklearn.model_selection import GroupKFold

    acc = np.array([m["account_id"] for m in metas])
    if len(set(acc)) < k:
        raise ValueError(f"need at least {k} development accounts for {k} outer folds, found {len(set(acc))}")
    g = np.full(len(metas), -1)
    for i, (_, b) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(acc)), groups=acc)):
        g[b] = i
    return g


def _accounts(metas: list[dict], mask: np.ndarray) -> list[str]:
    return sorted({metas[i]["account_id"] for i in np.flatnonzero(mask)})


def _digest(accounts: list[str]) -> str:
    return hashlib.sha256("\n".join(accounts).encode()).hexdigest()[:16]


def fold_roles(metas: list[dict], split_of: dict, groups: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Session masks for outer group k: stage_fit (inner train), tune_and_calibrate (inner val), evaluate."""
    split = np.array([split_of[m["session_id"]] for m in metas])
    if (split == "test").any():
        raise ValueError("test sessions must never reach the cross-fitting harness")
    ev = groups == k
    return {"stage_fit": ~ev & (split == "train"), "tune_and_calibrate": ~ev & (split == "val"), "evaluate": ev}


def provenance(metas: list[dict], roles: dict[str, np.ndarray]) -> dict:
    """Account sets per role, with sizes and hashes; raises if the evaluated accounts touch any fitting role."""
    acc = {r: _accounts(metas, m) for r, m in roles.items()}
    ev = set(acc["evaluate"])
    for r in ("stage_fit", "tune_and_calibrate"):
        both = ev & set(acc[r])
        if both:
            raise AssertionError(f"evaluated accounts also used for {r}: {sorted(both)[:5]}")
    return {r: {"sessions": int(roles[r].sum()), "accounts": len(a), "accounts_sha256_16": _digest(a)}
            for r, a in acc.items()}


def check_partition(metas: list[dict], roles: dict[str, np.ndarray], k: int) -> None:
    """Each fitting role needs every class and both fraud labels, or the scorer cannot be fitted as specified.
    Fails with the fold, role and what is missing instead of misaligning class columns deep inside a fit."""
    for r in ("stage_fit", "tune_and_calibrate"):
        idx = np.flatnonzero(roles[r])
        classes = {metas[i]["agent_class"] for i in idx}
        fraud = {bool(metas[i]["is_fraud"]) for i in idx}
        missing = [c for c in CLASSES if c not in classes] + [f"is_fraud={v}" for v in (False, True) if v not in fraud]
        if missing:
            raise ValueError(f"outer fold {k}: {r} partition ({len(idx)} sessions) lacks {', '.join(missing)}; "
                             "the fold cannot be fitted as kya.model.train specifies")


def fit_fold(X: np.ndarray, metas: list[dict], split_of: dict, roles: dict[str, np.ndarray], calibration: str, *,
             histories=None, key=None, grid=GRID):
    """The scorer kya.model.train fits from this fold's stage_fit and tune_and_calibrate sessions only."""
    idx = np.flatnonzero(roles["stage_fit"] | roles["tune_and_calibrate"])
    return train(X[idx], [metas[i] for i in idx], split_of, mandate_key=key, histories=histories, grid=grid,
                 risk_calibration=calibration, log=lambda s: None)


def crossfit(X: np.ndarray, metas: list[dict], split_of: dict, *, histories=None, key=None,
             calibrations=CALIBRATIONS, k: int = OUTER_FOLDS, grid=GRID, log=print) -> dict:
    """Cross-fitted class probabilities and p_fraud for every development session, per calibration."""
    for c in calibrations:
        if c not in RISK_CALIBRATIONS:
            raise ValueError(f"unknown risk calibration {c!r}")
    groups = outer_folds(metas, k)
    roles = [fold_roles(metas, split_of, groups, f) for f in range(k)]
    prov = [provenance(metas, r) for r in roles]
    for f, r in enumerate(roles):
        check_partition(metas, r, f)
    n = len(metas)
    out = {c: {"p_fraud": np.full(n, np.nan), "probs": np.full((n, len(CLASSES)), np.nan), "folds": []}
           for c in calibrations}
    for f, r in enumerate(roles):
        n_fit = int((r["stage_fit"] | r["tune_and_calibrate"]).sum())
        for c in calibrations:
            t0 = time.perf_counter()
            model = fit_fold(X, metas, split_of, r, c, histories=histories, key=key, grid=grid)
            ev = np.flatnonzero(r["evaluate"])
            probs, p = model.predict_batch(X[ev])
            out[c]["probs"][ev], out[c]["p_fraud"][ev] = probs, p
            out[c]["folds"].append({"fold": f, "risk_floor": model.info["risk_floor"],
                                    "stage1_params": model.info["stage1_params"],
                                    "stage2_params": model.info["stage2_params"],
                                    "seconds": round(time.perf_counter() - t0, 1)})
            log(f"  outer fold {f}, {c}: fitted on {n_fit} sessions, scored {len(ev)}")
    for c in calibrations:
        assert not np.isnan(out[c]["p_fraud"]).any(), "every development session must be scored once"
    return {"groups": groups, "provenance": prov, "pred": out}


def summarise(pred: dict, metas: list[dict], split_of: dict, waiver: tuple[float, float | None] | None = None) -> dict:
    """Metrics of one calibration's cross-fitted predictions, on all development sessions and per original split."""
    from sklearn.metrics import brier_score_loss, log_loss

    split = np.array([split_of[m["session_id"]] for m in metas])
    y = np.array([m["is_fraud"] for m in metas], dtype=float)
    p, probs = pred["p_fraud"], pred["probs"]
    res = {}
    for name, mask in (("all", np.ones(len(metas), bool)), ("val", split == "val"), ("train", split == "train")):
        mm = [m for m, keep in zip(metas, mask) if keep]
        cls = class_metrics([m["agent_class"] for m in mm], [CLASSES[i] for i in probs[mask].argmax(axis=1)])
        y1 = np.array([CLASSES.index(m["agent_class"]) for m in mm])
        row = {"n": int(mask.sum()), "accounts": len({m["account_id"] for m in mm}),
               "class_macro_f1": cls["macro_f1"],
               "class_log_loss": float(log_loss(y1, np.clip(probs[mask], 1e-9, 1), labels=range(len(CLASSES)))),
               "fraud_log_loss": float(log_loss(y[mask], p[mask], labels=[0, 1])),
               "fraud_brier": float(brier_score_loss(y[mask], p[mask])),
               "reference_policy": operating_point(p[mask], mm),
               "reliability": reliability(p[mask], y[mask])}
        if waiver is not None:
            row["waiver_policy"] = operating_point(p[mask], mm, min_step_up_p=waiver[0], max_waived_loss_inr=waiver[1])
        res[name] = row
    return res


def calibration_only(X: np.ndarray, metas: list[dict], split_of: dict, *, histories=None, key=None,
                     calibrations=CALIBRATIONS, waiver=None, grid=GRID) -> dict:
    """The existing calibration-only views (eval/dev_select.py: val_cv, train_oof_cv, val_insample) on the same
    data, for side-by-side comparison with the cross-fitted estimate. Fitted as dev_select fits them."""
    ref = train(X, metas, split_of, mandate_key=key, histories=histories, keep_dev_scores=True, grid=grid,
                log=lambda s: None)
    ds = ref.dev_scores
    mv, mt = [metas[i] for i in ds["val_index"]], [metas[i] for i in ds["train_index"]]
    y_va = np.array([m["is_fraud"] for m in mv], dtype=float)
    y_tr = np.array([m["is_fraud"] for m in mt], dtype=float)
    g_va = np.array([m["account_id"] for m in mv])
    g_tr = np.array([m["account_id"] for m in mt])
    out = {}
    for c in calibrations:
        v = calibrated(c, ds["val_raw"], y_va, ds["train_oof_raw"], y_tr, g_va, g_tr)
        out[c] = {}
        for view, mm in (("val_cv", mv), ("train_oof_cv", mt), ("val_insample", mv)):
            out[c][view] = {"reference_policy": operating_point(v[view], mm)}
            if waiver is not None:
                out[c][view]["waiver_policy"] = operating_point(v[view], mm, min_step_up_p=waiver[0],
                                                                max_waived_loss_inr=waiver[1])
    return out


def run(data_dir: str | Path = DATA_DIR, out_json: str | Path | None = OUT_JSON, calibrations=CALIBRATIONS,
        waiver: tuple[float, float | None] | None = (0.02, 100.0), log=print) -> dict:
    t0 = time.perf_counter()
    X, metas, split_of, histories, key = build_dev_dataset(data_dir)
    log(f"development sessions: {Counter(split_of[m['session_id']] for m in metas)} (test skipped)")
    cf = crossfit(X, metas, split_of, histories=histories, key=key, calibrations=calibrations, log=log)
    out = {"data_fingerprint": data_fingerprint(data_dir), "outer_folds": OUTER_FOLDS, "seed": 0,
           "calibrations": list(calibrations), "waiver": list(waiver) if waiver else None,
           "risk_floor_clip": P_FLOOR, "provenance": cf["provenance"],
           "fold_sizes": [int((cf["groups"] == f).sum()) for f in range(OUTER_FOLDS)],
           "results": {c: {"summary": summarise(cf["pred"][c], metas, split_of, waiver),
                           "folds": cf["pred"][c]["folds"]} for c in calibrations},
           "calibration_only": calibration_only(X, metas, split_of, histories=histories, key=key,
                                                calibrations=calibrations, waiver=waiver),
           "seconds": round(time.perf_counter() - t0, 1)}
    if out_json:
        Path(out_json).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        log(f"wrote {out_json}")
    return out


# ------------------------------------------------------------------ G1-C confirmation gate (report/DEV-SELECTION.md)
CONFIRM_WAIVER = (0.02, 100.0)
CONFIRM_STEP_UP_BUDGET = 0.05
CONFIRM_NOT_ABOVE_REFERENCE = ("fraud_allowed", "fraud_allowed_inr", "legit_hold", "legit_block")


def confirm_waiver(out: dict, calibration: str = DEFAULT_RISK_CALIBRATION) -> dict:
    """Apply the pre-registered G1-C gate to a run() output: in each of the four views (calibration-only val_cv and
    train_oof_cv, cross-fitted val and train) the waiver's legitimate step-up rate is at most 5% and fraud allowed,
    fraud INR allowed, legitimate holds and legitimate blocks are no higher than the no-waiver reference. Reads the
    JSON only; scores nothing."""
    if [float(x) for x in (out.get("waiver") or ())] != list(CONFIRM_WAIVER):
        raise ValueError(f"run was made with waiver {out.get('waiver')}, the registered one is {CONFIRM_WAIVER}")
    co = out["calibration_only"][calibration]
    cf = out["results"][calibration]["summary"]
    views = {"calibration-only val_cv": co["val_cv"], "calibration-only train_oof_cv": co["train_oof_cv"],
             "cross-fitted val": cf["val"], "cross-fitted train": cf["train"]}
    report, failures = {}, []
    for name, v in views.items():
        ref, wav = v["reference_policy"], v["waiver_policy"]
        checks = {"legit_step_up_rate": wav["legit_step_up_rate"] <= CONFIRM_STEP_UP_BUDGET}
        checks.update({k: wav[k] <= ref[k] for k in CONFIRM_NOT_ABOVE_REFERENCE})
        report[name] = {"checks": checks, "waiver": {k: wav[k] for k in ("legit_step_up_rate", *CONFIRM_NOT_ABOVE_REFERENCE,
                                                                       "legit_hold_block_per_1000", "cost_per_1000")},
                        "reference": {k: ref[k] for k in ("legit_step_up_rate", *CONFIRM_NOT_ABOVE_REFERENCE,
                                                          "legit_hold_block_per_1000", "cost_per_1000")}}
        failures += [f"{name}: {k} ({wav[k]:g} with the waiver, "
                     + (f"budget {CONFIRM_STEP_UP_BUDGET:g})" if k == "legit_step_up_rate" else f"{ref[k]:g} without)")
                     for k, ok in checks.items() if not ok]
    return {"confirmed": not failures, "failures": failures, "views": report,
            "data_fingerprint": out.get("data_fingerprint"), "calibration": calibration}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=str(DATA_DIR))
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--confirm", metavar="JSON", default=None,
                    help="apply the G1-C waiver confirmation gate to an existing output and print it (scores nothing)")
    args = ap.parse_args()
    if args.confirm:
        res = confirm_waiver(json.loads(Path(args.confirm).read_text(encoding="utf-8")))
        print(json.dumps(res, indent=1, sort_keys=True))
        return
    run(args.data, args.out)


if __name__ == "__main__":
    main()

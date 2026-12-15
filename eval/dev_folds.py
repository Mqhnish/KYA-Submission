"""Development-only proxy for unseen-framework generalisation (train and validation splits; test is never read).

    .venv/bin/python -m eval.dev_folds            # or: make devfolds
    writes eval/dev_folds.json and prints the tables used in report/DEV-SELECTION.md (Priority 2)

Folds (fixed before any candidate was scored; also in report/ASSUMPTIONS.md). Train and val accounts are pooled and cut
into ACCOUNT_FOLDS account groups. For each scripted-bot and LLM-agent framework F present in development data and each
group k: the evaluation part is every session on group k's accounts; the fit part is every session on the other
accounts except F's; INNER_VAL_SHARE of the fit accounts form the inner validation split, used for the stage-1 grid and
the isotonic class calibration exactly as kya.model.train uses val. F's sessions on fit accounts are not used. Every
development session is evaluated once per F. The in-distribution view uses the same account groups with nothing held
out.

Methods: the reference stage 1, the candidates in kya.model.CLASS_METHODS, and the rule classifier (baseline).

Selection rule (fixed before scoring): see SELECTION_RULE and select(). If the winner changes stage-2 inputs it is
retrained on the real train/val split and checked in the Priority 1 views of eval/dev_select.py (combination()).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eval.dev_select import build_dev_dataset, calibrated, operating_point
from eval.metrics import class_metrics
from kya.features import feature_names
from kya.model import (CLASS_METHODS, CLASSES, DATA_DIR, REFERENCE_RISK_CALIBRATION, RULE_BLEND_WEIGHT, blend_with_rule,
                       calibrate_classes, fit_stage1, rule_class_onehot, train)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "eval" / "dev_folds.json"
ACCOUNT_FOLDS = 3
INNER_VAL_SHARE = 0.18  # about the 15/85 val share of the real split
SEED = 0
TRAINED = ("reference", "regularised", "fw_prune", "no_mandate_use", "rule_signals")  # rule_blend reuses the reference trees
METHODS = CLASS_METHODS + ("rule_classifier",)
STAGE2_UNCHANGED = ("reference", "rule_blend", "rule_classifier")  # stage-2 inputs are the reference's
COMBO_CALIBRATIONS = ("platt_val", "beta_pooled")
COMBO_KEYS = ("cost_total", "fraud_allowed", "fraud_allowed_inr", "legit_step_up", "legit_non_allow", "legit_block")

SELECTION_RULE = {
    "min_mean_lofo_gain": 0.005,      # 1. mean LOFO macro-F1 at least this much above the reference
    "max_heldout_recall_drop": 0.02,  # 2. no framework's held-out recall more than this below the reference
    "max_indist_drop": 0.005,         # 3. in-distribution macro-F1 no more than this below the reference
    "assistive_no_fewer": True,       # 4. assistive sessions classed human: no fewer (in-distribution, summed LOFO)
    "tie": 0.001,                     # winner: highest mean LOFO macro-F1; within this, higher in-distribution
}


# ----------------------------------------------------------------------------------------------- folds
def heldout_frameworks(metas: list[dict]) -> list[str]:
    """Non-human frameworks in development data, scripted bots first, then LLM agents."""
    out = []
    for cls in ("scripted_bot", "llm_agent"):
        out += sorted({m["framework"] for m in metas if m["agent_class"] == cls})
    return out


def account_groups(metas: list[dict], k: int = ACCOUNT_FOLDS) -> np.ndarray:
    """Account-group id (0..k-1) for every session; GroupKFold by account, so groups share no account."""
    from sklearn.model_selection import GroupKFold

    acc = np.array([m["account_id"] for m in metas])
    g = np.full(len(metas), -1)
    for i, (_, b) in enumerate(GroupKFold(n_splits=k).split(np.zeros(len(acc)), groups=acc)):
        g[b] = i
    return g


def inner_split(fit: np.ndarray, metas: list[dict], seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Split the fit rows by account into inner train and inner validation (INNER_VAL_SHARE of accounts)."""
    from sklearn.model_selection import GroupShuffleSplit

    idx = np.flatnonzero(fit)
    acc = np.array([metas[i]["account_id"] for i in idx])
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=INNER_VAL_SHARE, random_state=seed)
                .split(idx, groups=acc))
    tr, va = np.zeros(len(metas), bool), np.zeros(len(metas), bool)
    tr[idx[a]], va[idx[b]] = True, True
    return tr, va


def fold_masks(metas: list[dict], groups: np.ndarray, heldout: str | None):
    """(k, inner_train, inner_val, eval) masks for each account group, holding out framework ``heldout``."""
    fw = np.array([m["framework"] for m in metas])
    for k in range(groups.max() + 1):
        ev = groups == k
        fit = ~ev if heldout is None else (~ev & (fw != heldout))
        tr, va = inner_split(fit, metas)
        yield k, tr, va, ev


# ----------------------------------------------------------------------------------------------- fitting
def predict_view(X: np.ndarray, metas: list[dict], groups: np.ndarray, heldout: str | None, log=print,
                 methods=None, trained=None) -> dict:
    """Predicted class index for every session under every method, for one view (heldout=None: in-distribution)."""
    methods = METHODS if methods is None else methods
    trained = TRAINED if trained is None else trained
    y1 = np.array([CLASSES.index(m["agent_class"]) for m in metas])
    acc = np.array([m["account_id"] for m in metas])
    fw = np.array([m["framework"] for m in metas])
    feats = feature_names()
    pred = {m: np.full(len(metas), -1) for m in methods}
    pruned = {}
    for k, tr, va, ev in fold_masks(metas, groups, heldout):
        for method in trained:
            s1 = fit_stage1(X, feats, y1, acc, tr, va, method=method, frameworks=fw, oof=False,
                            log=lambda s: None)
            probs = calibrate_classes(s1["cal1"], s1["stage1"].predict_proba(X[ev]))
            pred[method][ev] = probs.argmax(axis=1)
            if method == "reference" and "rule_blend" in pred:
                pred["rule_blend"][ev] = blend_with_rule(probs, X[ev], RULE_BLEND_WEIGHT).argmax(axis=1)
            if method == "fw_prune":
                pruned[k] = s1["pruned"]
        if "rule_classifier" in pred:
            pred["rule_classifier"][ev] = rule_class_onehot(X[ev]).argmax(axis=1)
        log(f"  view {heldout or 'in-distribution'}: account group {k} done "
            f"(fit {int(tr.sum())}, inner val {int(va.sum())}, eval {int(ev.sum())})")
    assert all((p >= 0).all() for p in pred.values()), "every session must be evaluated once"
    return {"pred": pred, "fw_prune_dropped": pruned}


def view_metrics(pred: np.ndarray, metas: list[dict], heldout: str | None) -> dict:
    y = [m["agent_class"] for m in metas]
    p = [CLASSES[i] for i in pred]
    cm = class_metrics(y, p)
    hard = [i for i, m in enumerate(metas) if m["hard_mode"]]
    assist = [i for i, m in enumerate(metas) if m["assistive"]]
    out = {"macro_f1": cm["macro_f1"], "recall": {c: cm["per_class"][c]["recall"] for c in CLASSES},
           "confusion": cm["confusion"]["rows_true_cols_pred"],
           "hard_mode_macro_f1": class_metrics([y[i] for i in hard], [p[i] for i in hard])["macro_f1"],
           "assistive_n": len(assist), "assistive_as_human": sum(p[i] == "human" for i in assist)}
    by_fw = {}
    for f in sorted({m["framework"] for m in metas}):
        ix = [i for i, m in enumerate(metas) if m["framework"] == f]
        by_fw[f] = {"n": len(ix), "recall": float(np.mean([p[i] == y[i] for i in ix])),
                    "predicted": dict(Counter(p[i] for i in ix))}
    out["by_framework"] = by_fw
    if heldout is not None:
        out["heldout_recall"] = by_fw[heldout]["recall"]
        out["heldout_predicted"] = by_fw[heldout]["predicted"]
        out["heldout_n"] = by_fw[heldout]["n"]
    return out


# ----------------------------------------------------------------------------------------------- selection
def summarise(views: dict, frameworks: list[str], methods=None) -> dict:
    out = {}
    for method in (METHODS if methods is None else methods):
        lofo = {f: views[f][method]["macro_f1"] for f in frameworks}
        rec = {f: views[f][method]["heldout_recall"] for f in frameworks}
        out[method] = {
            "lofo_macro_f1": lofo, "mean_lofo_macro_f1": float(np.mean(list(lofo.values()))),
            "heldout_recall": rec, "mean_heldout_recall": float(np.mean(list(rec.values()))),
            "indist_macro_f1": views["in_distribution"][method]["macro_f1"],
            "indist_hard_mode_macro_f1": views["in_distribution"][method]["hard_mode_macro_f1"],
            "assistive_as_human_indist": views["in_distribution"][method]["assistive_as_human"],
            "assistive_as_human_lofo_sum": sum(views[f][method]["assistive_as_human"] for f in frameworks),
        }
    return out


def qualifies(c: dict, ref: dict, rule: dict = SELECTION_RULE) -> tuple[bool, list[str]]:
    why = []
    gain = c["mean_lofo_macro_f1"] - ref["mean_lofo_macro_f1"]
    if gain < rule["min_mean_lofo_gain"] - 1e-12:
        why.append(f"mean LOFO macro-F1 gain {gain:+.4f} < {rule['min_mean_lofo_gain']}")
    for f, r in c["heldout_recall"].items():
        if r < ref["heldout_recall"][f] - rule["max_heldout_recall_drop"] - 1e-12:
            why.append(f"held-out recall on {f} {r:.3f} vs reference {ref['heldout_recall'][f]:.3f}")
    d = c["indist_macro_f1"] - ref["indist_macro_f1"]
    if d < -rule["max_indist_drop"] - 1e-12:
        why.append(f"in-distribution macro-F1 {d:+.4f}")
    if rule["assistive_no_fewer"]:
        for key in ("assistive_as_human_indist", "assistive_as_human_lofo_sum"):
            if c[key] < ref[key]:
                why.append(f"{key} {c[key]} < reference {ref[key]}")
    return not why, why


def select(summary: dict, rule: dict = SELECTION_RULE) -> dict:
    """Apply the pre-declared rule. Returns {'qualifiers': [...] (best first), 'why_not': {...}}."""
    ref = summary["reference"]
    why_not, qual = {}, []
    for method, c in summary.items():
        if method == "reference":
            continue
        ok, why = qualifies(c, ref, rule)
        why_not[method] = why
        if ok:
            qual.append(method)
    if qual:
        best = max(summary[m]["mean_lofo_macro_f1"] for m in qual)
        top = sorted((m for m in qual if summary[m]["mean_lofo_macro_f1"] >= best - rule["tie"]),
                     key=lambda m: -summary[m]["indist_macro_f1"])
        rest = sorted((m for m in qual if m not in top), key=lambda m: -summary[m]["mean_lofo_macro_f1"])
        qual = top + rest
    return {"qualifiers": qual, "why_not": why_not}


# ----------------------------------------------------------------------------------------------- combination
def combination(X, metas, split_of, histories, key, methods, log=print) -> dict:
    """Retrain the full scorer on the real train/val split with each stage-1 method and score the Priority 1
    development views (val_cv, train_oof_cv, val_insample) for each calibration in COMBO_CALIBRATIONS."""
    out = {}
    for method in methods:
        model = train(X, metas, split_of, mandate_key=key, histories=histories, keep_dev_scores=True,
                      class_method=method, risk_calibration=REFERENCE_RISK_CALIBRATION, log=lambda s: None)
        ds = model.dev_scores
        mv = [metas[i] for i in ds["val_index"]]
        mt = [metas[i] for i in ds["train_index"]]
        y_va = np.array([m["is_fraud"] for m in mv], dtype=float)
        y_tr = np.array([m["is_fraud"] for m in mt], dtype=float)
        g_va = np.array([m["account_id"] for m in mv])
        g_tr = np.array([m["account_id"] for m in mt])
        probs_va, _ = model.predict_batch(X[ds["val_index"]])
        cls_va = class_metrics([m["agent_class"] for m in mv], [CLASSES[i] for i in probs_va.argmax(axis=1)])
        res = {"stage1_params": model.info["stage1_params"],
               "class_excluded_extra": model.info.get("class_excluded_extra", []),
               "val_class_macro_f1_insample": cls_va["macro_f1"]}
        for kind in COMBO_CALIBRATIONS:
            c = calibrated(kind, ds["val_raw"], y_va, ds["train_oof_raw"], y_tr, g_va, g_tr)
            res[kind] = {"val_cv": operating_point(c["val_cv"], mv),
                         "train_oof_cv": operating_point(c["train_oof_cv"], mt),
                         "val_insample": operating_point(c["val_insample"], mv),
                         "val_cv_p": c["val_cv"]}
        out[method] = res
        log(f"  combination: {method} retrained and scored")
    return out


def combination_ok(combo: dict, method: str) -> tuple[bool, list[str]]:
    """With platt_val, no worse than the reference scorer on COMBO_KEYS in val_cv and train_oof_cv."""
    why = []
    for view in ("val_cv", "train_oof_cv"):
        c, r = combo[method]["platt_val"][view], combo["reference"]["platt_val"][view]
        for k in COMBO_KEYS:
            if c[k] > r[k] + 1e-9:
                why.append(f"{view} {k} {c[k]:.0f} > reference {r[k]:.0f}")
    return not why, why


# ----------------------------------------------------------------------------------------------- run
def run(data_dir: str | Path = DATA_DIR, out_json: str | Path | None = OUT_JSON, log=print) -> dict:
    t0 = time.perf_counter()
    X, metas, split_of, histories, key = build_dev_dataset(data_dir)
    log(f"development sessions: {dict(Counter(split_of[m['session_id']] for m in metas))} (test skipped)")
    frameworks = heldout_frameworks(metas)
    groups = account_groups(metas)
    views, dropped = {}, {}
    for f in [None] + frameworks:
        name = f or "in_distribution"
        r = predict_view(X, metas, groups, f, log=log)
        views[name] = {m: view_metrics(r["pred"][m], metas, f) for m in METHODS}
        dropped[name] = r["fw_prune_dropped"]
    summary = summarise(views, frameworks)
    sel = select(summary)
    combo = combination(X, metas, split_of, histories, key, ("reference",) + CLASS_METHODS[1:], log=log)
    combo_checks = {m: combination_ok(combo, m) for m in CLASS_METHODS[1:]}
    # rule_blend must leave every action unchanged (stage 2 sees the unmixed probabilities)
    for kind in COMBO_CALIBRATIONS:
        assert np.array_equal(combo["rule_blend"][kind]["val_cv_p"], combo["reference"][kind]["val_cv_p"])
    selected, trail = "reference", []
    for m in sel["qualifiers"]:
        if m == "rule_classifier":
            trail.append(f"{m}: not a scorer candidate (baseline)")
            continue
        if m in STAGE2_UNCHANGED:
            selected = m
            trail.append(f"{m}: stage-2 inputs unchanged, actions identical")
            break
        ok, why = combo_checks[m]
        if ok:
            selected = m
            trail.append(f"{m}: passes the Priority 1 combination check")
            break
        trail.append(f"{m}: fails the combination check ({'; '.join(why)})")
    for c in combo.values():
        for kind in COMBO_CALIBRATIONS:
            c[kind].pop("val_cv_p")
    out = {"frameworks": frameworks, "account_folds": ACCOUNT_FOLDS, "inner_val_share": INNER_VAL_SHARE,
           "n_sessions": len(metas), "selection_rule": SELECTION_RULE, "summary": summary, "views": views,
           "fw_prune_dropped": dropped, "selection": sel, "combination": combo,
           "combination_checks": {m: {"ok": ok, "why_not": why} for m, (ok, why) in combo_checks.items()},
           "selection_trail": trail, "selected": selected,
           "runtime_s": round(time.perf_counter() - t0, 1)}
    _print(out, log)
    if out_json is not None:
        Path(out_json).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        log(f"wrote {out_json}")
    return out


def _print(out: dict, log) -> None:
    S, fws = out["summary"], out["frameworks"]
    log("\nLOFO macro-F1 (all development sessions, the named framework unseen) and held-out recall:")
    log("method | " + " | ".join(fws) + " | mean | in-distribution | hard mode (in-dist) | assistive human (in-dist, LOFO sum)")
    for m, s in S.items():
        cells = [f"{s['lofo_macro_f1'][f]:.3f} ({s['heldout_recall'][f]:.3f})" for f in fws]
        log(f"{m} | " + " | ".join(cells) + f" | {s['mean_lofo_macro_f1']:.3f} ({s['mean_heldout_recall']:.3f}) | "
            f"{s['indist_macro_f1']:.3f} | {s['indist_hard_mode_macro_f1']:.3f} | "
            f"{s['assistive_as_human_indist']}, {s['assistive_as_human_lofo_sum']}")
    log("\nheld-out framework sessions, predicted class:")
    for f in fws:
        log(f"  {f}: " + "; ".join(f"{m} {out['views'][f][m]['heldout_predicted']}" for m in METHODS))
    log("fw_prune dropped (per view, per account group): "
        + json.dumps({k: sorted({x for v in d.values() for x in v}) for k, d in out["fw_prune_dropped"].items()}))
    log("\nselection rule: " + json.dumps(out["selection_rule"]))
    for m, why in out["selection"]["why_not"].items():
        log(f"  {m}: {'qualifies' if not why else '; '.join(why)}")
    log("\nPriority 1 views with each stage-1 method (legit step-up / hold / block / non-allow, cost per 1,000, "
        "fraud allowed, INR at risk):")
    for m, c in out["combination"].items():
        for kind in COMBO_CALIBRATIONS:
            for view in ("val_cv", "train_oof_cv"):
                o = c[kind][view]
                log(f"  {m} + {kind} {view}: {o['legit_step_up']} ({100 * o['legit_step_up_rate']:.1f}%) / "
                    f"{o['legit_hold']} / {o['legit_block']} / {o['legit_non_allow']}, {o['cost_per_1000']:,.0f}, "
                    f"{o['fraud_allowed']}, {o['fraud_allowed_inr']:,.0f}; friction {o['legit_friction_inr']:,.0f}, "
                    f"assistive non-allow {o['assistive_non_allow']}/{o['assistive_n']}")
        log(f"  {m}: val class macro-F1 (in-sample calibration) {c['val_class_macro_f1_insample']:.3f}; "
            f"extra excluded {c['class_excluded_extra']}")
    for m, chk in out["combination_checks"].items():
        log(f"  combination check {m}: {'ok' if chk['ok'] else '; '.join(chk['why_not'])}")
    log("trail: " + " | ".join(out["selection_trail"]))
    log(f"selected: {out['selected']} (runtime {out['runtime_s']} s)")


def run_finals_inputs(data_dir=DATA_DIR, out_json=ROOT / 'eval/dev_fold_inputs.json', log=print):
    """The three stage-1 input candidates preregistered on 2026-12-03."""
    methods = ('reference', 'no_mandate_use', 'rule_signals')
    X, metas, split_of, histories, key = build_dev_dataset(data_dir)
    frameworks = heldout_frameworks(metas)
    groups = account_groups(metas)
    views = {}
    for f in [None] + frameworks:
        r = predict_view(X, metas, groups, f, log=log, methods=methods, trained=methods)
        views[f or 'in_distribution'] = {m: view_metrics(r['pred'][m], metas, f) for m in methods}
    summary = summarise(views, frameworks, methods=methods)
    selection = select(summary)
    # Select only qualifying candidates, then apply the pre-existing combination gate.
    combos = combination(X, metas, split_of, histories, key,
                         ('reference',) + tuple(selection['qualifiers']), log=log)
    checks = {m: combination_ok(combos, m) for m in selection['qualifiers']}
    selected = next((m for m in selection['qualifiers'] if checks[m][0]), 'reference')
    for c in combos.values():
        for kind in COMBO_CALIBRATIONS:
            c[kind].pop('val_cv_p')
    result = dict(frameworks=frameworks, summary=summary, views=views, selection=selection,
                  combination=combos, combination_checks=checks, selected=selected)
    Path(out_json).write_text(json.dumps(result, indent=2, default=float) + '\n')
    log(json.dumps(summary, indent=2))
    log(f'Selected {selected}; train/val only')
    return result


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--finals-inputs', action='store_true')
    args = ap.parse_args()
    if args.finals_inputs:
        run_finals_inputs()
    else:
        run()


if __name__ == "__main__":
    main()

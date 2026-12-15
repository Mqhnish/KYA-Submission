"""Metric helpers for the evaluation harness. Plain numpy / scikit-learn; no state."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from kya import policy

CLASSES = ("human", "scripted_bot", "llm_agent")


def class_metrics(y_true: Sequence[str], y_pred: Sequence[str], classes: Sequence[str] = CLASSES) -> dict:
    """Per-class precision / recall / F1 / support, macro-F1 over classes present in y_true, confusion matrix."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    y_true, y_pred = list(y_true), list(y_pred)
    n = len(y_true)
    if n == 0:
        return {"n": 0}
    present = [c for c in classes if c in set(y_true)]
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=list(classes), zero_division=0)
    per = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
           for i, c in enumerate(classes)}
    macro = float(np.mean([per[c]["f1"] for c in present])) if present else float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=list(classes)).tolist()
    acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
    return {"n": n, "macro_f1": macro, "macro_over": present, "accuracy": acc, "per_class": per,
            "confusion": {"labels": list(classes), "rows_true_cols_pred": cm}}


def fraud_auc(y: Sequence[int], score: Sequence[float]) -> dict:
    """ROC-AUC and PR-AUC (average precision); None when only one label is present."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    y, score = np.asarray(y), np.asarray(score, dtype=float)
    out = {"n": int(len(y)), "n_fraud": int(y.sum()), "n_legit": int((1 - y).sum())}
    if len(set(y.tolist())) < 2:
        out.update(roc_auc=None, pr_auc=None)
    else:
        out.update(roc_auc=float(roc_auc_score(y, score)), pr_auc=float(average_precision_score(y, score)))
    return out


def threshold_at_fpr(legit_scores: Sequence[float], target_fpr: float) -> float:
    """Smallest threshold t from the legit scores with share(score > t) <= target_fpr."""
    s = np.sort(np.asarray(legit_scores, dtype=float))
    if len(s) == 0:
        return 0.5
    for t in np.unique(s):
        if np.mean(s > t) <= target_fpr:
            return float(t)
    return float(s[-1])


def recall_at_threshold(y: Sequence[int], score: Sequence[float], t: float) -> dict:
    y, score = np.asarray(y), np.asarray(score, dtype=float)
    flag = score > t
    rec = float(flag[y == 1].mean()) if (y == 1).any() else None
    fpr = float(flag[y == 0].mean()) if (y == 0).any() else None
    return {"threshold": float(t), "recall": rec, "fpr": fpr}


def cost_summary(actions: Sequence[str], is_fraud: Sequence[bool], amounts: Sequence[float],
                 costs: policy.CostMatrix = policy.DEFAULT_COSTS) -> dict:
    """Realised cost of a list of actions under the cost matrix, with friction and loss split out."""
    actions, is_fraud, amounts = list(actions), np.asarray(is_fraud, bool), np.asarray(amounts, float)
    c = np.array([costs.cost(a, bool(f), float(x)) for a, f, x in zip(actions, is_fraud, amounts)])
    n = len(actions)
    legit = ~is_fraud
    acts = np.array(actions)
    out = {
        "n": n,
        "total_inr": float(c.sum()),
        "per_session_inr": float(c.mean()) if n else 0.0,
        "per_1000_sessions_inr": float(c.mean() * 1000) if n else 0.0,
        "fraud_loss_inr": float(c[is_fraud].sum()),
        "friction_inr": float(c[legit].sum()),
        "legit_step_up_rate": float((acts[legit] == "step_up").mean()) if legit.any() else None,
        "legit_non_allow_rate": float((acts[legit] != "allow").mean()) if legit.any() else None,
        "legit_block_rate": float((acts[legit] == "block").mean()) if legit.any() else None,
        "fraud_allow_rate": float((acts[is_fraud] == "allow").mean()) if is_fraud.any() else None,
        "action_counts": {a: int((acts == a).sum()) for a in policy.ACTIONS},
        "legit_sessions": int(legit.sum()),
        "legit_action_counts": {a: int((acts[legit] == a).sum()) for a in policy.ACTIONS},
        "fraud_action_counts": {a: int((acts[is_fraud] == a).sum()) for a in policy.ACTIONS},
        "fraud_allowed": int((acts[is_fraud] == "allow").sum()),
        "fraud_allowed_inr": float(amounts[is_fraud & (acts == "allow")].sum()),
    }
    out[f"per_1000_at_{PREVALENCE_SCENARIO:g}_fraud_inr"] = per_1000_at_prevalence(c, is_fraud, PREVALENCE_SCENARIO)
    return out


#: Scenario prevalence for re-weighted cost (1% of sessions fraudulent). A scenario, not a measured base rate.
PREVALENCE_SCENARIO = 0.01


def per_1000_at_prevalence(costs_per_session, is_fraud, prevalence: float = PREVALENCE_SCENARIO) -> float | None:
    """Cost per 1,000 sessions if a share ``prevalence`` of sessions were fraudulent, keeping each class's realised
    per-session cost: 1000 * (prevalence * mean fraud cost + (1 - prevalence) * mean legitimate cost). It assumes the
    per-class decisions on this mix would carry over to the other mix. None if a class is absent."""
    c, f = np.asarray(costs_per_session, float), np.asarray(is_fraud, bool)
    if not f.any() or f.all():
        return None
    return float(1000.0 * (prevalence * c[f].mean() + (1.0 - prevalence) * c[~f].mean()))


def reduction(new: float, base: float) -> float | None:
    """Share of cost removed relative to a baseline (0.6 = 60% lower)."""
    return None if base <= 0 else float(1.0 - new / base)


def percentiles(values: Sequence[float]) -> dict:
    v = np.asarray(values, dtype=float)
    if len(v) == 0:
        return {"runs": 0}
    return {"runs": int(len(v)), "p50_ms": float(np.percentile(v, 50)), "p95_ms": float(np.percentile(v, 95)),
            "p99_ms": float(np.percentile(v, 99)), "max_ms": float(v.max()), "mean_ms": float(v.mean())}


def calibration_check(y, probabilities, bins: int = 10) -> dict:
    """Equal-width binary reliability (including empty bins); p=1 belongs to the last bin."""
    y, p = np.asarray(y, float), np.asarray(probabilities, float)
    if y.ndim != 1 or p.shape != y.shape or not len(y):
        raise ValueError("expected equally sized nonempty vectors")
    if not np.isfinite(p).all() or not np.isfinite(y).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("probabilities must be finite and in [0, 1]")
    if not np.isin(y, [0, 1]).all() or bins < 1:
        raise ValueError("binary labels and positive bin count required")
    assigned = np.minimum((p * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for k in range(bins):
        mask = assigned == k
        n = int(mask.sum())
        mean = float(p[mask].mean()) if n else None
        observed = float(y[mask].mean()) if n else None
        if n:
            ece += n / len(y) * abs(mean - observed)
        table.append(dict(lo=k / bins, hi=(k + 1) / bins, n=n, mean_p=mean, observed=observed))
    return dict(n=len(y), brier=float(np.mean((p - y) ** 2)), ece=float(ece), reliability=table)


def summary_values(y_class, predicted_class, y_fraud, p_fraud, actions, amounts) -> dict:
    """Scalar summary estimands, with undefined denominators represented by None."""
    cm = class_metrics(y_class, predicted_class)
    auc = fraud_auc(y_fraud, p_fraud)
    cost = cost_summary(actions, y_fraud, amounts)
    return {"macro_f1": cm.get("macro_f1"),
            **{f"recall_{c}": cm.get("per_class", {}).get(c, {}).get("recall")
               if c in set(y_class) else None for c in CLASSES},
            "roc_auc": auc["roc_auc"], "pr_auc": auc["pr_auc"],
            "cost_per_1000": cost["per_1000_sessions_inr"],
            "scenario_cost_per_1000": cost[f"per_1000_at_{PREVALENCE_SCENARIO:g}_fraud_inr"],
            "legit_step_up_rate": cost["legit_step_up_rate"],
            "fraud_not_allowed_rate": None if cost["fraud_allow_rate"] is None else 1 - cost["fraud_allow_rate"],
            "legit_hold_block_per_1000": 1000 * sum(a in ("hold", "block") and not f
                                                    for a, f in zip(actions, y_fraud)) / len(actions)}


def account_bootstrap(accounts, y_class, predicted_class, y_fraud, p_fraud, actions, amounts,
                      draws: int = 1000, seed: int = 2026) -> dict:
    """Resample whole accounts, retaining multiplicity and variable cluster sizes.

    Percentile CIs condition on fitted models; undefined draws are omitted per estimand,
    and their valid count is disclosed (no finite draws => null interval).
    """
    arrays = [np.asarray(v) for v in (accounts, y_class, predicted_class, y_fraud, p_fraud, actions, amounts)]
    if not len(arrays[0]) or any(len(v) != len(arrays[0]) for v in arrays) or draws < 1:
        raise ValueError("nonempty aligned arrays and positive draws required")
    accounts, *data = arrays
    unique = np.unique(accounts)
    clusters = [np.flatnonzero(accounts == a) for a in unique]
    point = summary_values(*data)
    sampled = {k: [] for k in point}
    rng = np.random.default_rng(seed)
    for _ in range(draws):
        ix = np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))])
        for k, value in summary_values(*(a[ix] for a in data)).items():
            if value is not None and np.isfinite(value):
                sampled[k].append(value)
    return dict(draws=draws, seed=seed, n_accounts=len(unique), confidence=0.95,
                intervals={k: dict(estimate=point[k], valid_draws=len(v),
                                   low=float(np.percentile(v, 2.5)) if v else None,
                                   high=float(np.percentile(v, 97.5)) if v else None)
                           for k, v in sampled.items()})


def framework_table(frameworks, heldout_frameworks, y_class, predicted_class, y_fraud, p_fraud) -> dict:
    """Slices for frameworks absent from training; does not retrain on evaluation rows.

    Macro-F1 is over true classes present in each slice. Fraud AUC is null for a
    single-label slice. This differs from development proxy folds that refit models.
    """
    fw, y, pred, fraud, p = map(np.asarray, (frameworks, y_class, predicted_class, y_fraud, p_fraud))
    out = {}
    for name in sorted(heldout_frameworks):
        mask = fw == name
        if mask.any():
            out[name] = dict(macro_f1=class_metrics(y[mask], pred[mask])["macro_f1"],
                             macro_over=sorted(set(y[mask])), **fraud_auc(fraud[mask], p[mask]))
    return out


def evaluation_rigour(accounts, frameworks, heldout_frameworks, y_class, predicted_class,
                      class_probabilities, y_fraud, p_fraud, actions, amounts, masks=None, draws=1000) -> dict:
    """Shared by the eventual held-out evaluation and the validation-only smoke command."""
    data = [np.asarray(v) for v in (accounts, y_class, predicted_class, y_fraud, p_fraud, actions, amounts)]
    masks = {"all": np.ones(len(data[0]), bool), **(masks or {})}
    return dict(bootstrap={name: account_bootstrap(*(v[mask] for v in data), draws=draws)
                           for name, mask in masks.items() if np.any(mask)},
                calibration={"p_fraud": calibration_check(y_fraud, p_fraud),
                             **{c: calibration_check(np.asarray(y_class) == c, np.asarray(class_probabilities)[:, i])
                                for i, c in enumerate(CLASSES)}},
                heldout_frameworks=framework_table(frameworks, heldout_frameworks, y_class, predicted_class,
                                                   y_fraud, p_fraud))


def render_rigour(rigour: dict) -> str:
    """Markdown calibration and framework sections shared with development verification."""
    lines = ["## Calibration check", "", "Ten equal-width bins; stage 1 is one-vs-rest per class.", "",
             "| Probability | Brier | ECE |", "|---|---:|---:|"]
    for name, c in rigour["calibration"].items():
        lines.append(f"| {name} | {c['brier']:.6f} | {c['ece']:.6f} |")
    lines += ["", "| Probability | Bin | n | Mean p | Observed |", "|---|---|---:|---:|---:|"]
    for name, c in rigour["calibration"].items():
        for b in c["reliability"]:
            mean = 'n/a' if b['mean_p'] is None else f"{b['mean_p']:.6f}"
            observed = 'n/a' if b['observed'] is None else f"{b['observed']:.6f}"
            lines.append(f"| {name} | {b['lo']:.1f}–{b['hi']:.1f} | {b['n']} | {mean} | {observed} |")
    lines += ["", "## Leave-one-framework-out evaluation", "",
              "Frameworks absent from training, scored separately with the frozen model; no evaluation-time refit. "
              "Macro-F1 uses the classes present in each slice; one-label fraud AUC is n/a.", "",
              "| Framework | n | Macro-F1 | Fraud ROC-AUC |", "|---|---:|---:|---:|"]
    for name, c in rigour['heldout_frameworks'].items():
        auc = 'n/a' if c['roc_auc'] is None else f"{c['roc_auc']:.6f}"
        lines.append(f"| {name} | {c['n']} | {c['macro_f1']:.6f} | {auc} |")
    if not rigour['heldout_frameworks']:
        lines.append("| No held-out framework present in this split | 0 | n/a | n/a |")
    return '\n'.join(lines) + '\n'

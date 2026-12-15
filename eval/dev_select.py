"""Development-only diagnosis and candidate selection (train and validation splits; the test split is never read).

    .venv/bin/python -m eval.dev_select            # or: make devselect
    writes eval/dev_selection.json and prints the tables used in report/DEV-SELECTION.md

1. Diagnosis. The reference scorer (the default `make train` specification) is fitted on train and calibrated on
   val exactly as `kya.model.train` does. For every legitimate validation session that is not allowed it records
   p_fraud, the class probabilities, the amount, the expected cost of each action, the guard, any mandate override
   and the break-even amount above which a step-up is cheaper than an allow. Causes are grouped and counted. The
   same is repeated on account-grouped out-of-fold scores of the train split, which no calibrator was fitted on.
2. Candidates. Stage-2 calibrators in `kya.model.RISK_CALIBRATIONS`. Each is evaluated
   * val_cv: 5-fold cross-validation on val grouped by account; the calibrator is refitted without the scored
     fold (pooled candidates keep all train out-of-fold scores in their fit), so no val session is scored by a
     calibrator that saw it;
   * train_oof_cv: the train out-of-fold scores, 5 account-grouped folds; val-only calibrators see none of train,
     pooled ones are refitted without the scored fold;
   * val_insample: the calibrator fitted on all of its data, as the trained scorer would be.
   Scope of these views (remediation F05, 2026-12-05): they cross-validate the stage-2 calibrator only. Both
   stages are fitted on all of train, both hyperparameter grids and the stage-1 isotonic calibration use all of
   val, and the train out-of-fold stage-2 scores use stage-1 inputs from models that saw the other train folds. So
   they are calibration-only estimates, not end-to-end ones; eval/dev_crossfit.py gives the end-to-end estimate.
   The risk floor is held at the reference 0.001 in every view, the cost matrix, guards and mandate rules are the
   defaults.
3. Selection rule (stated as fixed before the candidates were scored, but committed with its results, so git
   history cannot confirm the timing; also in report/ASSUMPTIONS.md). A candidate qualifies
   only if, on val_cv, its legitimate step-up rate is below the reference and its legitimate non-allow count,
   realised cost, fraudulent sessions allowed and INR at risk are each no higher than the reference, and the same
   four no-worse conditions hold on train_oof_cv. Among qualifiers the lowest val_cv step-up rate wins, then cost.
   If none qualifies the reference is kept.
   A second check, added after the first run and reported beside the rule without changing ``selected``, flags a
   candidate that raises legitimate holds, blocks or friction INR on either view (``harm_shift``).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from kya import policy
from kya.features import SessionState, feature_names
from kya.model import (CLASSES, DATA_DIR, P_FLOOR, REFERENCE_RISK_CALIBRATION, RISK_CALIBRATIONS, data_fingerprint,
                       decision_prefix, fit_risk_calibrator, load_histories, load_ledgers, load_mandate_key,
                       load_registry, train)

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "eval" / "dev_selection.json"
CV_FOLDS = 5
LOW_RISK = 0.03  # p_fraud below this counts as "low risk" in the cause grouping
RELIABILITY_BINS = (0.0, 0.0015, 0.003, 0.01, 0.03, 0.1, 0.3, 0.7, 0.9, 1.0 + 1e-9)


def build_dev_dataset(data_dir: str | Path = DATA_DIR, behaviour: bool = False):
    """Features at the decision point for train and val sessions only. Test sessions are skipped before any
    feature is computed, so nothing about them reaches this module. ``behaviour`` appends the development
    candidates of kya.features.BEHAVIOUR_FEATURES."""
    from generator import load_sessions, load_split

    d = Path(data_dir)
    split_of = load_split(d / "split.json")
    histories = load_histories(d / "history.json")
    ledgers = load_ledgers(d / "history.json")
    registry = load_registry(d / "registry.json")
    key = load_mandate_key(d / "split.json")
    names = feature_names(behaviour)
    rows, metas = [], []
    for meta, events in load_sessions(d / "sessions.jsonl"):
        if split_of[meta["session_id"]] == "test":
            continue
        st = SessionState(mandate_key=key, history=histories.get(meta["account_id"]),
                          ledger=ledgers.get(meta["account_id"]), registry=registry,
                          behaviour=behaviour)
        amount = 0.0
        for ev in decision_prefix(events):
            st.update(ev)
            if ev.get("type") == "txn_initiate":
                amount += float(ev.get("amount_inr") or 0.0)
        f = st.features()
        rows.append([f[n] for n in names])
        m = dict(meta)
        m["decision_amount_inr"] = amount
        m["mandate_codes"] = st.reason_codes()
        m["paid_transfer"] = st.paid_transfer
        m["bare_transfer"] = st.bare_transfer
        metas.append(m)
    return np.asarray(rows, dtype=float), metas, split_of, histories, key


# ----------------------------------------------------------------------------------------------- metrics
def operating_point(p: np.ndarray, metas: list[dict], min_step_up_p: float = 0.0,
                    max_waived_loss_inr: float | None = None) -> dict:
    """Realised outcome of the default policy at calibrated risks ``p``."""
    legit = [not m["is_fraud"] for m in metas]
    acts = [policy.decide(float(pi), m["decision_amount_inr"], m["mandate_codes"], min_step_up_p=min_step_up_p,
                          max_waived_loss_inr=max_waived_loss_inr).action for pi, m in zip(p, metas)]
    each = [policy.DEFAULT_COSTS.cost(a, m["is_fraud"], m["amount_inr"]) for a, m in zip(acts, metas)]
    cost = sum(each)
    friction = sum(c for c, m in zip(each, metas) if not m["is_fraud"])
    n_legit = sum(legit)
    la = Counter(a for a, l in zip(acts, legit) if l)
    fraud_allowed = [m for a, m in zip(acts, metas) if m["is_fraud"] and a == "allow"]
    assist = [a for a, m in zip(acts, metas) if m["assistive"]]
    return {
        "n": len(metas), "n_legit": n_legit, "n_fraud": len(metas) - n_legit,
        "legit_step_up": la["step_up"], "legit_hold": la["hold"], "legit_block": la["block"],
        "legit_non_allow": n_legit - la["allow"],
        "legit_hold_block_per_1000": 1000 * (la["hold"] + la["block"]) / len(metas),
        "legit_step_up_rate": la["step_up"] / n_legit, "legit_hold_rate": la["hold"] / n_legit,
        "legit_block_rate": la["block"] / n_legit, "legit_non_allow_rate": (n_legit - la["allow"]) / n_legit,
        "cost_total": cost, "cost_per_1000": 1000.0 * cost / len(metas),
        "legit_friction_inr": friction, "fraud_loss_inr": cost - friction,
        "fraud_allowed": len(fraud_allowed), "fraud_allowed_inr": sum(m["amount_inr"] for m in fraud_allowed),
        "assistive_n": len(assist), "assistive_non_allow": sum(a != "allow" for a in assist),
    }


def reliability(p: np.ndarray, y: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in zip(RELIABILITY_BINS[:-1], RELIABILITY_BINS[1:]):
        k = (p >= lo) & (p < hi)
        if k.any():
            out.append({"lo": lo, "hi": min(hi, 1.0), "n": int(k.sum()), "fraud": int(y[k].sum()),
                        "observed": float(y[k].mean()), "mean_p": float(p[k].mean()),
                        "expected_fraud": float(p[k].sum())})
    return out


def break_even_amount(p: float) -> float:
    """Amount above which step-up has lower expected cost than allow at risk p (default matrix)."""
    c = policy.DEFAULT_COSTS
    gain = (c.fraud_share["allow"] - c.fraud_share["step_up"]) * p
    return float("inf") if gain <= 0 else c.legit["step_up"] * (1.0 - p) / gain


def diagnose(p: np.ndarray, metas: list[dict], X: np.ndarray, probs: np.ndarray | None = None) -> dict:
    """Trace every legitimate non-allow decision and group the causes."""
    ix = {n: i for i, n in enumerate(feature_names())}
    cases, causes, detail = [], Counter(), Counter()
    for i, m in enumerate(metas):
        if m["is_fraud"]:
            continue
        pi, amount = float(p[i]), m["decision_amount_inr"]
        d = policy.decide(pi, amount, m["mandate_codes"])
        if d.action == "allow":
            continue
        x = X[i]
        if d.overridden_by:
            cause = "mandate_override"
        elif d.guard == "RISKY_SESSION_NO_AMOUNT":
            cause = "guard_no_amount_step_up"
        elif pi <= P_FLOOR + 1e-12:
            cause = "risk_at_floor"
        elif d.action == "block":
            cause = "block_high_risk"
        elif d.guard == "LOW_CONFIDENCE_NO_BLOCK":
            cause = "guard_block_lowered_to_hold"
        elif pi < LOW_RISK:
            cause = f"low_risk_amount_above_break_even_{d.action}"
        else:
            cause = f"elevated_risk_{d.action}"
        causes[cause] += 1
        tags = []
        if x[ix["mandate_valid"]] >= 0.5:
            tags.append("verified_mandate")
        if x[ix["new_payee_txns"]] >= 0.5:
            tags.append("new_payee")
        else:
            tags.append("known_payee")
        if x[ix["has_history"]] < 0.5:
            tags.append("no_history")
        if x[ix["amount_z_max"]] >= 2.0:
            tags.append("amount_z_ge_2")
        if m["assistive"]:
            tags.append("assistive")
        cls = None
        if probs is not None:
            cls = CLASSES[int(np.argmax(probs[i]))]
            if cls != m["agent_class"]:
                tags.append("class_mismatch")
            if float(np.max(probs[i])) < 0.9:
                tags.append("class_conf_lt_0.9")
        for t in tags:
            detail[(cause, t)] += 1
        cases.append({
            "session_id": m["session_id"], "agent_class": m["agent_class"], "framework": m["framework"],
            "scenario": m["scenario"], "assistive": bool(m["assistive"]), "amount_inr": amount,
            "p_fraud": pi, "class_pred": cls,
            "class_probs": None if probs is None else [float(v) for v in probs[i]],
            "action": d.action, "cost_optimal": d.cost_optimal, "guard": d.guard,
            "overridden_by": list(d.overridden_by),
            "expected_costs": {k: round(v, 2) for k, v in d.expected_costs.items()},
            "break_even_amount": break_even_amount(pi), "cause": cause, "tags": tags,
        })
    return {"causes": dict(causes.most_common()),
            "cause_tags": {f"{c}|{t}": n for (c, t), n in sorted(detail.items())}, "cases": cases}


# ----------------------------------------------------------------------------------------------- views
def _folds(groups: np.ndarray, k: int = CV_FOLDS):
    from sklearn.model_selection import GroupKFold

    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def calibrated(kind: str, raw_va, y_va, raw_tr, y_tr, g_va, g_tr) -> dict[str, np.ndarray]:
    """p_fraud for val and train-OOF under calibrator ``kind`` in the three views (floor 0.001)."""
    pooled = kind.endswith("_pooled")
    clip = lambda q: np.clip(q, P_FLOOR, 1.0 - P_FLOOR)  # noqa: E731

    def fit(rv, yv, rt, yt):
        if pooled:
            return fit_risk_calibrator(kind, np.concatenate([rv, rt]), np.concatenate([yv, yt]))
        return fit_risk_calibrator(kind, rv, yv)

    full = fit(raw_va, y_va, raw_tr, y_tr)
    val_cv = np.zeros(len(raw_va))
    for a, b in _folds(g_va):
        val_cv[b] = fit(raw_va[a], y_va[a], raw_tr, y_tr).predict(raw_va[b])
    tr_cv = np.zeros(len(raw_tr))
    for a, b in _folds(g_tr):
        tr_cv[b] = fit(raw_va, y_va, raw_tr[a], y_tr[a]).predict(raw_tr[b])
    return {"val_cv": clip(val_cv), "train_oof_cv": clip(tr_cv), "val_insample": clip(full.predict(raw_va)),
            "params": {k: float(v) for k, v in vars(full).items() if isinstance(v, float)}}


def qualifies(cand: dict, ref: dict) -> tuple[bool, list[str]]:
    why = []
    v, rv = cand["val_cv"], ref["val_cv"]
    if not v["legit_step_up"] < rv["legit_step_up"]:
        why.append("val_cv step-ups not below reference")
    for view in ("val_cv", "train_oof_cv"):
        c, r = cand[view], ref[view]
        for key in ("legit_non_allow", "cost_total", "fraud_allowed", "fraud_allowed_inr"):
            if c[key] > r[key] + 1e-9:
                why.append(f"{view} {key} {c[key]:.0f} > reference {r[key]:.0f}")
    return not why, why


def harm_shift(cand: dict, ref: dict) -> list[str]:
    """Post-hoc check added after the first run (report/DEV-SELECTION.md): does a candidate move legitimate users
    to more severe actions? Reported next to the pre-declared rule; it does not change ``selected``."""
    out = []
    for view in ("val_cv", "train_oof_cv"):
        for key in ("legit_block", "legit_hold", "legit_friction_inr"):
            if cand[view][key] > ref[view][key] + 1e-9:
                out.append(f"{view} {key} {cand[view][key]:.0f} > reference {ref[view][key]:.0f}")
    return out


def run(data_dir: str | Path = DATA_DIR, out_json: str | Path | None = OUT_JSON, log=print) -> dict:
    X, metas, split_of, histories, key = build_dev_dataset(data_dir)
    log(f"development sessions: {Counter(split_of[m['session_id']] for m in metas)} (test skipped)")
    ref = train(X, metas, split_of, mandate_key=key, histories=histories, keep_dev_scores=True,
                risk_calibration=REFERENCE_RISK_CALIBRATION, log=log)
    ds = ref.dev_scores
    vi, ti = ds["val_index"], ds["train_index"]
    mv, mt = [metas[i] for i in vi], [metas[i] for i in ti]
    y_va = np.array([m["is_fraud"] for m in mv], dtype=float)
    y_tr = np.array([m["is_fraud"] for m in mt], dtype=float)
    g_va = np.array([m["account_id"] for m in mv])
    g_tr = np.array([m["account_id"] for m in mt])
    probs_va, p_va = ref.predict_batch(X[vi])

    out: dict = {"risk_floor": ref.info["risk_floor"], "n_val": len(mv), "n_train": len(mt)}
    out["diagnosis_val"] = diagnose(p_va, mv, X[vi], probs_va)
    out["reliability_val"] = reliability(p_va, y_va)
    p_tr_ref = np.clip(ref.cal2.predict(ds["train_oof_raw"]), ref.info["risk_floor"], 1.0 - P_FLOOR)
    out["diagnosis_train_oof"] = diagnose(p_tr_ref, mt, X[ti])
    out["diagnosis_train_oof"].pop("cases")
    out["reliability_train_oof"] = reliability(p_tr_ref, y_tr)
    out["reference_val_operating_point"] = operating_point(p_va, mv)

    cands = {}
    for kind in RISK_CALIBRATIONS:
        c = calibrated(kind, ds["val_raw"], y_va, ds["train_oof_raw"], y_tr, g_va, g_tr)
        cands[kind] = {"params": c["params"],
                       "val_cv": operating_point(c["val_cv"], mv),
                       "train_oof_cv": operating_point(c["train_oof_cv"], mt),
                       "val_insample": operating_point(c["val_insample"], mv),
                       "reliability_val_cv": reliability(c["val_cv"], y_va),
                       "reliability_train_oof_cv": reliability(c["train_oof_cv"], y_tr)}
        if kind == "platt_val":
            # the reference's own in-sample point must reproduce the trained scorer on val
            assert np.allclose(c["val_insample"], p_va), "reference calibrator does not match the trained scorer"
    ref_c = cands["platt_val"]
    winners = []
    for kind, c in cands.items():
        if kind == "platt_val":
            c["qualifies"], c["why_not"] = None, ["reference"]
            continue
        c["qualifies"], c["why_not"] = qualifies(c, ref_c)
        c["harm_shift"] = harm_shift(c, ref_c)
        if c["qualifies"]:
            winners.append(kind)
    out["candidates"] = cands
    out["val_cv_changes"] = {}
    for kind in RISK_CALIBRATIONS[1:]:
        ref_p = calibrated("platt_val", ds["val_raw"], y_va, ds["train_oof_raw"], y_tr, g_va, g_tr)["val_cv"]
        new_p = calibrated(kind, ds["val_raw"], y_va, ds["train_oof_raw"], y_tr, g_va, g_tr)["val_cv"]
        changes = Counter()
        for m, a, b in zip(mv, ref_p, new_p):
            ra = policy.decide(float(a), m["decision_amount_inr"], m["mandate_codes"]).action
            na = policy.decide(float(b), m["decision_amount_inr"], m["mandate_codes"]).action
            if ra != na:
                changes[f"{'fraud' if m['is_fraud'] else 'legit'} {ra}->{na}"] += 1
        out["val_cv_changes"][kind] = dict(sorted(changes.items()))
    out["selected"] = (min(winners, key=lambda k: (cands[k]["val_cv"]["legit_step_up_rate"],
                                                   cands[k]["val_cv"]["cost_total"])) if winners else "platt_val")
    _print(out, log)
    if out_json is not None:
        Path(out_json).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        log(f"wrote {out_json}")
    return out


def _print(out: dict, log) -> None:
    log("\nlegitimate validation sessions not allowed, by cause (reference scorer):")
    for c, n in out["diagnosis_val"]["causes"].items():
        log(f"  {c:45s} {n}")
    log("  tags: " + ", ".join(f"{k}={v}" for k, v in out["diagnosis_val"]["cause_tags"].items()))
    log("legitimate train out-of-fold sessions not allowed, by cause:")
    for c, n in out["diagnosis_train_oof"]["causes"].items():
        log(f"  {c:45s} {n}")
    for name in ("reliability_val", "reliability_train_oof"):
        log(f"{name}: " + "; ".join(f"[{r['lo']:g},{r['hi']:g}) n={r['n']} fraud={r['fraud']} "
                                    f"expected={r['expected_fraud']:.1f}" for r in out[name]))
    hdr = ("view", "calibration", "step-up", "hold", "block", "non-allow", "cost/1000", "fraud allowed", "INR at risk",
           "assistive non-allow")
    log("\n" + " | ".join(hdr))
    for view in ("val_cv", "train_oof_cv", "val_insample"):
        for kind, c in out["candidates"].items():
            o = c[view]
            log(f"{view} | {kind} | {o['legit_step_up']}/{o['n_legit']} ({100 * o['legit_step_up_rate']:.1f}%) | "
                f"{o['legit_hold']} | {o['legit_block']} | {o['legit_non_allow']} "
                f"({100 * o['legit_non_allow_rate']:.1f}%) | {o['cost_per_1000']:,.0f} | {o['fraud_allowed']} | "
                f"{o['fraud_allowed_inr']:,.0f} | {o['assistive_non_allow']}/{o['assistive_n']}")
    log("\nfriction INR on legitimate / fraud loss INR (val_cv; train_oof_cv):")
    for kind, c in out["candidates"].items():
        log(f"  {kind}: {c['val_cv']['legit_friction_inr']:,.0f} / {c['val_cv']['fraud_loss_inr']:,.0f}; "
            f"{c['train_oof_cv']['legit_friction_inr']:,.0f} / {c['train_oof_cv']['fraud_loss_inr']:,.0f}")
    for kind, ch in out["val_cv_changes"].items():
        log(f"  val_cv decisions changed vs reference, {kind}: {ch}")
    for kind, c in out["candidates"].items():
        log(f"{kind}: params {c['params']}; qualifies={c['qualifies']}; {'; '.join(c['why_not'])}")
        if c.get("harm_shift"):
            log(f"  harm shift onto legitimate users: {'; '.join(c['harm_shift'])}")
    log(f"selected: {out['selected']}")


def select_step_up_budget(candidates: dict) -> float:
    """Pre-registered G1 gate, then pooled cost and smaller-threshold tie break."""
    ref = candidates[0.0]
    eligible = []
    for threshold, candidate in candidates.items():
        if threshold == 0:
            continue
        why = []
        for view in ("val_cv", "train_oof_cv"):
            c, r = candidate[view], ref[view]
            if c['legit_step_up_rate'] > .05 + 1e-12:
                why.append(f"{view}: step-up budget exceeded")
            for key in ("fraud_allowed", "fraud_allowed_inr", "legit_hold", "legit_block"):
                if c[key] > r[key] + 1e-9:
                    why.append(f"{view}: {key} increased")
        candidate['qualifies'], candidate['why_not'] = not why, why
        if not why:
            eligible.append(threshold)
    def rank(t):
        c = candidates[t]
        views = [c[v] for v in ("val_cv", "train_oof_cv")]
        return sum(v['cost_total'] for v in views) / sum(v['n'] for v in views), t
    return min(eligible, key=rank) if eligible else 0.0


def run_step_up_budget(data_dir=DATA_DIR, out_json=ROOT / 'eval/step_up_budget.json', log=print):
    X, metas, split, histories, key = build_dev_dataset(data_dir)
    ref = train(X, metas, split, mandate_key=key, histories=histories, keep_dev_scores=True,
                risk_calibration='beta_pooled', log=lambda _: None)
    ds = ref.dev_scores
    mv = [metas[i] for i in ds['val_index']]
    mt = [metas[i] for i in ds['train_index']]
    c = calibrated('beta_pooled', ds['val_raw'], np.array([m['is_fraud'] for m in mv], float),
                   ds['train_oof_raw'], np.array([m['is_fraud'] for m in mt], float),
                   np.array([m['account_id'] for m in mv]), np.array([m['account_id'] for m in mt]))
    candidates = {t: {v: operating_point(c[v], mt if v == 'train_oof_cv' else mv, min_step_up_p=t)
                      for v in ('val_cv', 'train_oof_cv', 'val_insample')} for t in (0.0, .005, .01, .02)}
    selected = select_step_up_budget(candidates)
    result = dict(calibration='beta_pooled', candidates=candidates, selected_min_step_up_p=selected,
                  scope='train/val only; account-grouped calibration CV and train OOF scores')
    Path(out_json).write_text(json.dumps(result, indent=2) + '\n')
    log(json.dumps(result, indent=2))
    return result


STEP_UP_P = 0.02  # selected on 2026-12-03 (G1)
WAIVER_CAPS = (100.0, 250.0, 500.0)  # pre-registered 2026-12-03 (G1 follow-up)


def waiver_detail(p: np.ndarray, metas: list[dict], t: float, cap: float | None) -> dict:
    """Sessions whose model step-up the waiver turns into allow, and those the cap keeps at step-up."""
    waived, kept = [], 0
    for pi, m in zip(p, metas):
        d = policy.decide(float(pi), m["decision_amount_inr"], m["mandate_codes"])
        if d.model_action != "step_up" or pi >= t:
            continue
        loss = float(pi) * float(m["decision_amount_inr"] or 0.0)
        if cap is None or loss <= cap:
            waived.append(loss)
        else:
            kept += 1
    return {"waived": len(waived), "kept_by_cap": kept, "max_waived_loss_inr": max(waived, default=0.0)}


def select_waiver_cap(candidates: dict) -> float | None:
    """Pre-registered: the smallest cap passing the G1 gates against no waiver; 'off' when none passes."""
    ref = candidates["off"]
    for cap in sorted(k for k in candidates if isinstance(k, float)):
        ok = True
        for view in ("val_cv", "train_oof_cv"):
            c, r = candidates[cap][view], ref[view]
            if c["legit_step_up_rate"] > .05 + 1e-12:
                ok = False
            for key in ("fraud_allowed", "fraud_allowed_inr", "legit_hold", "legit_block"):
                if c[key] > r[key] + 1e-9:
                    ok = False
        candidates[cap]["qualifies"] = ok
        if ok:
            return cap
    return None


def run_step_up_cap(data_dir=DATA_DIR, out_json=ROOT / "eval/step_up_cap.json", log=print):
    X, metas, split, histories, key = build_dev_dataset(data_dir)
    ref = train(X, metas, split, mandate_key=key, histories=histories, keep_dev_scores=True,
                risk_calibration="beta_pooled", log=lambda _: None)
    ds = ref.dev_scores
    mv = [metas[i] for i in ds["val_index"]]
    mt = [metas[i] for i in ds["train_index"]]
    c = calibrated("beta_pooled", ds["val_raw"], np.array([m["is_fraud"] for m in mv], float),
                   ds["train_oof_raw"], np.array([m["is_fraud"] for m in mt], float),
                   np.array([m["account_id"] for m in mv]), np.array([m["account_id"] for m in mt]))
    views = {"val_cv": mv, "train_oof_cv": mt}
    settings = {"off": (0.0, None), "uncapped": (STEP_UP_P, None)} | {cap: (STEP_UP_P, cap) for cap in WAIVER_CAPS}
    candidates = {}
    for name, (t, cap) in settings.items():
        candidates[name] = {}
        for v, ms in views.items():
            o = operating_point(c[v], ms, min_step_up_p=t, max_waived_loss_inr=cap)
            if t:
                o |= waiver_detail(c[v], ms, t, cap)
            candidates[name][v] = o
    selected = select_waiver_cap(candidates)
    result = dict(calibration="beta_pooled", min_step_up_p=STEP_UP_P, candidates={str(k): v for k, v in candidates.items()},
                  selected_max_waived_loss_inr=selected,
                  scope="train/val only; account-grouped calibration CV and train OOF scores")
    Path(out_json).write_text(json.dumps(result, indent=2) + "\n")
    for name, cand in candidates.items():
        for v in views:
            o = cand[v]
            log(f"{str(name):>9} {v:13} step-up {o['legit_step_up']}/{o['n_legit']} ({100 * o['legit_step_up_rate']:.2f}%)"
                f"  cost/1000 {o['cost_per_1000']:.2f}  fraud allowed {o['fraud_allowed']} (INR {o['fraud_allowed_inr']:.0f})"
                f"  holds {o['legit_hold']} blocks {o['legit_block']}"
                + (f"  waived {o['waived']} kept {o['kept_by_cap']} max p*A {o['max_waived_loss_inr']:.0f}"
                   if "waived" in o else ""))
    log(f"selected cap: {selected}")
    return result


# ------------------------------------------------------------------------------- legitimate holds and blocks
def hold_block_cause(d: policy.Decision, p: float) -> str:
    """Why a hold or block happened: a mandate floor, the low-confidence guard (block lowered to hold), a model
    block, or a cost-rule hold above or below p_fraud LOW_RISK."""
    if d.overridden_by:
        return "mandate_floor"
    if d.guard == "LOW_CONFIDENCE_NO_BLOCK":
        return "low_confidence_guard_hold"
    if d.action == "block":
        return "model_block"
    return "cost_hold_elevated_risk" if p >= LOW_RISK else "cost_hold_low_risk"


def hold_block_cells(p: np.ndarray, metas: list[dict], X: np.ndarray) -> dict:
    """Every hold and block (legitimate and fraudulent) by cause, with what lowering it to step_up would change in
    realised cost. Descriptive: nothing is selected from it."""
    ix = {n: i for i, n in enumerate(feature_names())}
    costs, cells, cases = policy.DEFAULT_COSTS, {}, []
    for i, m in enumerate(metas):
        d = policy.decide(float(p[i]), m["decision_amount_inr"], m["mandate_codes"])
        if d.action not in ("hold", "block"):
            continue
        cause = hold_block_cause(d, float(p[i]))
        kind = "fraud" if m["is_fraud"] else "legit"
        e = cells.setdefault(cause, {"legit": 0, "fraud": 0, "legit_cost_if_step_up": 0.0,
                                     "fraud_cost_if_step_up": 0.0})
        e[kind] += 1
        delta = costs.cost("step_up", m["is_fraud"], m["amount_inr"]) - costs.cost(d.action, m["is_fraud"],
                                                                                  m["amount_inr"])
        e[f"{kind}_cost_if_step_up"] += delta
        if not m["is_fraud"]:
            cases.append({"session_id": m["session_id"], "agent_class": m["agent_class"], "action": d.action,
                          "cause": cause, "p_fraud": float(p[i]), "amount_inr": m["decision_amount_inr"],
                          "new_payee": bool(X[i, ix["new_payee_txns"]] >= 0.5),
                          "amount_z_max": float(X[i, ix["amount_z_max"]]),
                          "has_history": bool(X[i, ix["has_history"]] >= 0.5), "assistive": bool(m["assistive"]),
                          "mandate_codes": list(m["mandate_codes"])})
    legit = sum(e["legit"] for e in cells.values())
    return {"n": len(metas), "legit_hold_block": legit, "legit_hold_block_per_1000": 1000.0 * legit / len(metas),
            "cells": dict(sorted(cells.items())), "legit_cases": sorted(cases, key=lambda c: -c["p_fraud"])}


def run_holds_diagnosis(data_dir=DATA_DIR, out_json=ROOT / "eval/holds_diagnosis.json", log=print) -> dict:
    """Legitimate holds and blocks under the default scorer (beta_pooled, waiver off) in the G1 views."""
    X, metas, split, histories, key = build_dev_dataset(data_dir)
    ref = train(X, metas, split, mandate_key=key, histories=histories, keep_dev_scores=True,
                risk_calibration="beta_pooled", log=lambda _: None)
    ds = ref.dev_scores
    vi, ti = ds["val_index"], ds["train_index"]
    mv, mt = [metas[i] for i in vi], [metas[i] for i in ti]
    c = calibrated("beta_pooled", ds["val_raw"], np.array([m["is_fraud"] for m in mv], float),
                   ds["train_oof_raw"], np.array([m["is_fraud"] for m in mt], float),
                   np.array([m["account_id"] for m in mv]), np.array([m["account_id"] for m in mt]))
    views = {"val_cv": hold_block_cells(c["val_cv"], mv, X[vi]),
             "train_oof_cv": hold_block_cells(c["train_oof_cv"], mt, X[ti])}
    result = {"calibration": "beta_pooled", "target_per_1000": 10, "views": views,
              "scope": "train/val only; account-grouped calibration CV and train OOF scores; descriptive"}
    if out_json:
        Path(out_json).write_text(json.dumps(result, indent=2) + "\n")
    for v, o in views.items():
        log(f"{v:13} legitimate hold+block {o['legit_hold_block']} of {o['n']} "
            f"({o['legit_hold_block_per_1000']:.2f} per 1,000)")
        for cause, e in o["cells"].items():
            log(f"  {cause:26} legit {e['legit']:4}  fraud {e['fraud']:5}  if step_up: legit "
                f"{e['legit_cost_if_step_up']:+10,.0f}  fraud {e['fraud_cost_if_step_up']:+13,.0f}")
    return result


GAMING = "mandate_gaming"
GAMING_FLOORS = (0.05, 0.10)  # pre-registered 2026-12-04 (G3)
GAMING_ALLOWED_GATE = 0.20  # val_cv gaming sessions allowed must be under this share


def gaming_point(p: np.ndarray, metas: list[dict], X: np.ndarray, floor: float) -> dict:
    """Realised outcome of the default policy with the G3 probability floor at ``floor`` (0 = the reference), with
    the gaming slice and the legitimate sessions the floor raises."""
    names = feature_names()
    ds = [policy.decide(float(pi), m["decision_amount_inr"], m["mandate_codes"],
                        features=dict(zip(names, map(float, x))), gaming_floor=floor)
          for pi, x, m in zip(p, X, metas)]
    acts = [d.action for d in ds]
    each = [policy.DEFAULT_COSTS.cost(a, m["is_fraud"], m["amount_inr"]) for a, m in zip(acts, metas)]
    legit = [not m["is_fraud"] for m in metas]
    la = Counter(a for a, l in zip(acts, legit) if l)
    n_legit = sum(legit)
    gaming = [a for a, m in zip(acts, metas) if m.get("scenario") == GAMING]
    fraud_allowed = [m for a, m in zip(acts, metas) if m["is_fraud"] and a == "allow"]
    friction = sum(c for c, l in zip(each, legit) if l)
    raised = [d.p_policy > pi for d, pi in zip(ds, p)]
    return {
        "n": len(metas), "n_legit": n_legit, "n_fraud": len(metas) - n_legit,
        "legit_step_up": la["step_up"], "legit_hold": la["hold"], "legit_block": la["block"],
        "legit_non_allow": n_legit - la["allow"],
        "legit_step_up_rate": la["step_up"] / n_legit if n_legit else 0.0,
        "legit_hold_block_per_1000": 1000 * (la["hold"] + la["block"]) / len(metas) if metas else 0.0,
        "cost_total": sum(each), "legit_friction_inr": friction, "fraud_loss_inr": sum(each) - friction,
        "fraud_allowed": len(fraud_allowed), "fraud_allowed_inr": sum(m["amount_inr"] for m in fraud_allowed),
        "gaming_n": len(gaming), "gaming_allowed": sum(a == "allow" for a in gaming),
        "gaming_allowed_share": (sum(a == "allow" for a in gaming) / len(gaming)) if gaming else None,
        "gaming_actions": dict(Counter(gaming)),
        "raised_legit": sum(r and l for r, l in zip(raised, legit)),
        "raised_fraud": sum(r and not l for r, l in zip(raised, legit)),
        "raised_gaming": sum(r and m.get("scenario") == GAMING for r, m in zip(raised, metas)),
    }


def gaming_decision_changes(p: np.ndarray, metas: list[dict], X: np.ndarray, floor: float) -> dict:
    """Decisions that differ from the reference floor 0, counted by gaming tactic (other sessions: "legitimate" or
    "other fraud"). Reported with the G3 result (2026-12-09 entry), not a gate."""
    names = feature_names()
    out: dict = {}
    for pi, x, m in zip(p, X, metas):
        f = dict(zip(names, map(float, x)))
        a, b = (policy.decide(float(pi), m["decision_amount_inr"], m["mandate_codes"], features=f,
                              gaming_floor=fl).action for fl in (0.0, floor))
        group = (m.get("gaming_tactic") or "unknown tactic") if m.get("scenario") == GAMING else (
            "other fraud" if m["is_fraud"] else "legitimate")
        row = out.setdefault(group, {"n": 0, "changed": 0, "changes": {}})
        row["n"] += 1
        if a != b:
            row["changed"] += 1
            row["changes"][f"{a}->{b}"] = row["changes"].get(f"{a}->{b}", 0) + 1
    return dict(sorted(out.items()))


def select_gaming_floor(candidates: dict) -> float:
    """Pre-registered G3 gate (report/DEV-SELECTION.md, "2026-12-04 — G3 pre-registration"): val_cv gaming allowed
    under 20%, the G1 step-up budget (5%) in both views, fraud allowed and INR at risk no higher than the reference in
    either view. Lowest pooled cost wins, ties to the smaller floor; no qualifier keeps 0. Marks each candidate's
    ``qualifies`` and ``why_not``."""
    ref = candidates[0.0]
    eligible = []
    for floor, cand in candidates.items():
        if floor == 0:
            continue
        why = []
        share = cand["val_cv"]["gaming_allowed_share"]
        if share is None:
            why.append("val_cv: no mandate_gaming session")
        elif not share < GAMING_ALLOWED_GATE:
            why.append(f"val_cv: gaming allowed {share:.1%} not under {GAMING_ALLOWED_GATE:.0%}")
        for view in ("val_cv", "train_oof_cv"):
            c, r = cand[view], ref[view]
            if c["legit_step_up_rate"] > .05 + 1e-12:
                why.append(f"{view}: step-up budget exceeded ({c['legit_step_up_rate']:.2%})")
            for key in ("fraud_allowed", "fraud_allowed_inr"):
                if c[key] > r[key] + 1e-9:
                    why.append(f"{view}: {key} increased")
        cand["qualifies"], cand["why_not"] = not why, why
        if not why:
            eligible.append(floor)

    def rank(f):
        views = [candidates[f][v] for v in ("val_cv", "train_oof_cv")]
        return sum(v["cost_total"] for v in views) / sum(v["n"] for v in views), f
    return min(eligible, key=rank) if eligible else 0.0


def run_gaming_floor(data_dir=DATA_DIR, out_json=ROOT / "eval/gaming_floor.json", log=print) -> dict:
    """G3 harness. Refuses to run (writes nothing) unless both train and val contain mandate_gaming sessions, as the
    pre-registration requires."""
    X, metas, split, histories, key = build_dev_dataset(data_dir)
    present = Counter(split[m["session_id"]] for m in metas if m.get("scenario") == GAMING)
    if not (present["train"] and present["val"]):
        out = {"status": "not_run", "reason": "mandate_gaming is not in both train and val", "gaming": dict(present)}
        log(json.dumps(out))
        return out
    ref = train(X, metas, split, mandate_key=key, histories=histories, keep_dev_scores=True,
                risk_calibration="beta_pooled", log=lambda _: None)
    ds = ref.dev_scores
    vi, ti = ds["val_index"], ds["train_index"]
    mv, mt = [metas[i] for i in vi], [metas[i] for i in ti]
    c = calibrated("beta_pooled", ds["val_raw"], np.array([m["is_fraud"] for m in mv], float),
                   ds["train_oof_raw"], np.array([m["is_fraud"] for m in mt], float),
                   np.array([m["account_id"] for m in mv]), np.array([m["account_id"] for m in mt]))
    views = {"val_cv": (c["val_cv"], mv, X[vi]), "train_oof_cv": (c["train_oof_cv"], mt, X[ti]),
             "val_insample": (c["val_insample"], mv, X[vi])}
    candidates = {f: {v: gaming_point(p, m, x, f) for v, (p, m, x) in views.items()}
                  for f in (0.0, *GAMING_FLOORS)}
    selected = select_gaming_floor(candidates)
    result = dict(status="run", calibration="beta_pooled", gaming=dict(present), candidates=candidates,
                  selected_gaming_floor=selected, scope="train/val only; account-grouped calibration CV and train OOF",
                  data_fingerprint=data_fingerprint(data_dir), waiver=list(policy.waiver_settings()),
                  decision_changes={f: {v: gaming_decision_changes(p, m, x, f) for v, (p, m, x) in views.items()}
                                    for f in GAMING_FLOORS})
    Path(out_json).write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    log(json.dumps(result, indent=2, default=float))
    return result


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-up-budget", action="store_true")
    ap.add_argument("--step-up-cap", action="store_true")
    ap.add_argument("--holds-diagnosis", action="store_true")
    ap.add_argument("--gaming-floor", action="store_true", help="G3 floor (runs only once gaming is in train and val)")
    ap.add_argument("--data", default=str(DATA_DIR))
    args = ap.parse_args()
    if args.holds_diagnosis:
        run_holds_diagnosis(data_dir=args.data)
    elif args.gaming_floor:
        run_gaming_floor(data_dir=args.data)
    elif args.step_up_cap:
        run_step_up_cap(data_dir=args.data)
    elif args.step_up_budget:
        run_step_up_budget(data_dir=args.data)
    else:
        run(data_dir=args.data)


if __name__ == "__main__":
    main()

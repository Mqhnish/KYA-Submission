"""Development-only evaluation of the accessibility-safe friction rule (train and validation; test is never read).

    .venv/bin/python -m eval.dev_accessible                 # or: make devaccess (the G9 re-registered rule)
    .venv/bin/python -m eval.dev_accessible --rule first    # the first registration, as run in a0e28d5's follow-up
    writes eval/dev_accessible_human.json (re-registered rule) or eval/dev_accessible.json (first registration) and
    prints the table used in report/DEV-SELECTION.md

The rule and its adoption criteria were written in report/DEV-SELECTION.md ("Accessibility-safe friction") and
committed before this script was first run. The scorer is the `make train` specification (fit on train, grid and
calibration on val, `beta_pooled`). Two views are scored with the rule off and on:
  * val: the validation sessions, scored by the trained scorer;
  * train_oof: the train sessions, scored with account-grouped out-of-fold stage-2 scores through the same
    calibrator.
The calibrator saw both views; the rule has no fitted parameter. The adoption decision printed at the end applies
the pre-written criteria and nothing else.

The re-registered rule ("2026-12-04 — G9 re-registration") is the first one with
``policy.CADENCE_ONLY_HUMAN_PRINCIPALS`` on: no declared agent, no attached mandate and the four mandate-use window
features missing. It adds criterion 6 (no cadence-only session has a declared agent or an attached mandate) and
reports whether mandate_gaming is in each view: a run without it is interim, not the deciding run.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from eval.dev_select import build_dev_dataset
from kya import policy
from kya.features import feature_names
from kya.model import DATA_DIR, P_FLOOR, train

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "eval" / "dev_accessible.json"  # first registration
OUT_JSON_HUMAN = ROOT / "eval" / "dev_accessible_human.json"  # G9 re-registration
RULES = ("human_principals", "first")
GAMING = "mandate_gaming"


@contextmanager
def cadence_rule(rule: str):
    """Score inside the given cadence-only definition: ``human_principals`` switches
    ``policy.CADENCE_ONLY_HUMAN_PRINCIPALS`` on for the block, ``first`` off; the module value is restored after."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}")
    old = policy.CADENCE_ONLY_HUMAN_PRINCIPALS
    policy.CADENCE_ONLY_HUMAN_PRINCIPALS = rule == "human_principals"
    try:
        yield
    finally:
        policy.CADENCE_ONLY_HUMAN_PRINCIPALS = old


def actions(p: np.ndarray, X: np.ndarray, metas: list[dict], on: bool) -> list[policy.Decision]:
    names = feature_names()
    return [policy.decide(float(pi), m["decision_amount_inr"], m["mandate_codes"],
                          features=dict(zip(names, map(float, x))), accessible_friction=on)
            for pi, x, m in zip(p, X, metas)]


def outcome(ds: list[policy.Decision], metas: list[dict], X: np.ndarray | None = None) -> dict:
    acts = [d.action for d in ds]
    each = [policy.DEFAULT_COSTS.cost(a, m["is_fraud"], m["amount_inr"]) for a, m in zip(acts, metas)]
    legit = [not m["is_fraud"] for m in metas]
    la = Counter(a for a, l in zip(acts, legit) if l)
    aa = Counter(a for a, m in zip(acts, metas) if m["assistive"])
    fraud_allowed = [m for a, m in zip(acts, metas) if m["is_fraud"] and a == "allow"]
    n_legit = sum(legit)
    friction = sum(c for c, l in zip(each, legit) if l)
    return {
        "n": len(metas), "n_legit": n_legit, "n_fraud": len(metas) - n_legit,
        "legit_step_up": la["step_up"], "legit_hold": la["hold"], "legit_block": la["block"],
        "legit_non_allow": n_legit - la["allow"], "legit_hold_block": la["hold"] + la["block"],
        "assistive_n": sum(aa.values()), "assistive_non_allow": sum(aa.values()) - aa["allow"],
        "assistive_step_up": aa["step_up"], "assistive_hold_block": aa["hold"] + aa["block"],
        "cost_total": sum(each), "legit_friction_inr": friction, "fraud_loss_inr": sum(each) - friction,
        "fraud_allowed": len(fraud_allowed), "fraud_allowed_inr": sum(m["amount_inr"] for m in fraud_allowed),
        "review_queue": sum(d.review_queue for d in ds),
        "cadence_only_legit": sum(d.cadence_only for d, l in zip(ds, legit) if l),
        "cadence_only_fraud": sum(d.cadence_only for d, l in zip(ds, legit) if not l),
        "cadence_only_assistive": sum(d.cadence_only for d, m in zip(ds, metas) if m["assistive"]),
        "cadence_only_hold_block": sum(d.cadence_only and d.action in ("hold", "block") for d in ds),
        "cadence_only_agent_or_mandate": _agent_or_mandate(ds, X),
        "cadence_only_by_scenario": dict(sorted(Counter(m.get("scenario", "?") for d, m in zip(ds, metas)
                                                        if d.cadence_only).items())),
    }


def _agent_or_mandate(ds: list[policy.Decision], X: np.ndarray | None) -> int:
    """Cadence-only sessions with a declared agent or an attached mandate (0 when no features are given)."""
    if X is None:
        return 0
    names = feature_names()
    ia, im = names.index("agent_declared"), names.index("mandate_present")
    return sum(d.cadence_only and (x[ia] >= 0.5 or x[im] >= 0.5) for d, x in zip(ds, X))


def criteria(off: dict, on: dict) -> list[str]:
    """Failed adoption criteria for one view (report/DEV-SELECTION.md); empty when all hold."""
    failed = []
    checks = [("1 fraud allowed", "fraud_allowed"), ("1 INR at risk", "fraud_allowed_inr"),
              ("2 legit non-allow", "legit_non_allow"), ("2 legit hold+block", "legit_hold_block"),
              ("3 assistive non-allow", "assistive_non_allow"), ("3 assistive hold+block", "assistive_hold_block"),
              ("4 total cost", "cost_total")]
    for label, key in checks:
        if on[key] > off[key] + 1e-9:
            failed.append(f"{label}: {on[key]:,.0f} > {off[key]:,.0f}")
    if on["cadence_only_hold_block"]:
        failed.append(f"5 cadence-only sessions held or blocked: {on['cadence_only_hold_block']}")
    if on.get("cadence_only_agent_or_mandate"):
        failed.append(f"6 cadence-only sessions with a declared agent or mandate: {on['cadence_only_agent_or_mandate']}")
    return failed


def run(data_dir: str | Path = DATA_DIR, out_json: str | Path | None = OUT_JSON_HUMAN, log=print,
        rule: str = "human_principals") -> dict:
    with cadence_rule(rule):
        return _run(data_dir, out_json, log, rule)


def _run(data_dir, out_json, log, rule: str) -> dict:
    X, metas, split_of, histories, key = build_dev_dataset(data_dir)
    log(f"development sessions: {Counter(split_of[m['session_id']] for m in metas)} (test skipped)")
    model = train(X, metas, split_of, mandate_key=key, histories=histories, keep_dev_scores=True, log=log)
    ds = model.dev_scores
    vi, ti = ds["val_index"], ds["train_index"]
    _, p_va = model.predict_batch(X[vi])
    p_tr = np.clip(model.cal2.predict(ds["train_oof_raw"]), model.info["risk_floor"], 1.0 - P_FLOOR)
    views = {"val": (p_va, X[vi], [metas[i] for i in vi]), "train_oof": (p_tr, X[ti], [metas[i] for i in ti])}

    out: dict = {"rule": rule, "risk_calibration": model.info["risk_calibration"],
                 "risk_floor": model.info["risk_floor"], "views": {}}
    for name, (p, Xv, mv) in views.items():
        off, on = actions(p, Xv, mv, False), actions(p, Xv, mv, True)
        changes = Counter()
        for a, b, m in zip(off, on, mv):
            if a.action != b.action:
                who = "fraud" if m["is_fraud"] else ("legit assistive" if m["assistive"] else "legit")
                changes[f"{who} {m.get('scenario', '?')} {a.action}->{b.action}"] += 1
        o_off, o_on = outcome(off, mv, Xv), outcome(on, mv, Xv)
        out["views"][name] = {"off": o_off, "on": o_on, "changes": dict(sorted(changes.items())),
                              "failed": criteria(o_off, o_on),
                              "gaming_sessions": sum(m.get("scenario") == GAMING for m in mv)}
    out["adopt"] = all(not v["failed"] for v in out["views"].values())
    out["deciding_run"] = all(v["gaming_sessions"] > 0 for v in out["views"].values())
    _print(out, log)
    if out_json is not None:
        Path(out_json).write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
        log(f"wrote {out_json}")
    return out


def _print(out: dict, log) -> None:
    hdr = ("view", "rule", "legit step-up", "hold", "block", "non-allow", "assistive non-allow", "assistive hold+block",
           "cost INR", "legit friction INR", "fraud loss INR", "fraud allowed", "INR at risk", "review queue",
           "cadence-only legit/fraud/assistive")
    log("\n" + " | ".join(hdr))
    for name, v in out["views"].items():
        for rule in ("off", "on"):
            o = v[rule]
            log(f"{name} | {rule} | {o['legit_step_up']}/{o['n_legit']} | {o['legit_hold']} | {o['legit_block']} | "
                f"{o['legit_non_allow']} | {o['assistive_non_allow']}/{o['assistive_n']} | "
                f"{o['assistive_hold_block']} | {o['cost_total']:,.0f} | {o['legit_friction_inr']:,.0f} | "
                f"{o['fraud_loss_inr']:,.0f} | {o['fraud_allowed']} | {o['fraud_allowed_inr']:,.0f} | "
                f"{o['review_queue']} | {o['cadence_only_legit']}/{o['cadence_only_fraud']}/"
                f"{o['cadence_only_assistive']}")
        log(f"  {name} decisions changed: {v['changes'] or 'none'}")
        log(f"  {name} cadence-only by scenario (rule on): {v['on']['cadence_only_by_scenario']}")
        log(f"  {name} mandate_gaming sessions in view: {v['gaming_sessions']}")
        log(f"  {name} failed criteria: {'; '.join(v['failed']) or 'none'}")
    log(f"rule: {out.get('rule', 'first')}; criteria all hold: {out['adopt']}")
    if not out.get("deciding_run", True):
        log("interim run: mandate_gaming is not in every development view, so this run cannot switch the flag on")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rule", choices=RULES, default="human_principals",
                    help="cadence-only definition: the G9 re-registration (default) or the first registration")
    ap.add_argument("--data", default=str(DATA_DIR))
    a = ap.parse_args(argv)
    run(data_dir=a.data, out_json=OUT_JSON_HUMAN if a.rule == "human_principals" else OUT_JSON, rule=a.rule)


if __name__ == "__main__":
    main()

"""Account-held development study. Run with --data pointing to an isolated train/val export."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from eval.dev_select import build_dev_dataset
from eval.metrics import cost_summary
from eval.run import batch_actions
from kya import model, policy


def summarize(actions, metas):
    cost = cost_summary(actions, [m["is_fraud"] for m in metas], [m["amount_inr"] for m in metas])
    legit = cost["legit_action_counts"]
    row = {k: cost[k] for k in ("per_1000_sessions_inr", "fraud_allowed", "fraud_allowed_inr",
                                "fraud_loss_inr", "legit_sessions", "legit_step_up_rate")}
    row.update(step_up=legit["step_up"], severe=legit["hold"] + legit["block"])
    for source in ("consented_human", "real_agent"):
        subset = [a for a, m in zip(actions, metas) if m["source"] == source and not m["is_fraud"]]
        row[source] = subset.count("allow")
        row[source + "_total"] = len(subset)
    return row


def choose(rows):
    base = rows["reference-beta"]
    risks = ("fraud_allowed", "fraud_allowed_inr", "fraud_loss_inr", "step_up", "severe")
    eligible = [name for name, row in rows.items() if all(row[k] <= base[k] for k in risks)
                and all(row[k] >= base[k] for k in ("consented_human", "real_agent"))]
    return min(eligible, key=lambda name: rows[name]["per_1000_sessions_inr"])


def bounded_actions(probabilities, metas, cap):
    return [policy.decide(float(p), m["decision_amount_inr"], m["mandate_codes"],
                          min_step_up_p=0.01, max_waived_loss_inr=cap).action
            for p, m in zip(probabilities, metas)]


def choose_followup(rows):
    risks = ("fraud_allowed", "fraud_allowed_inr", "fraud_loss_inr")
    return choose({name: row for name, row in rows.items()
                   if name == "reference-beta" or (name.startswith("A5-cap") and
                       all(row[k] <= rows["A5-beta"][k] for k in risks))})


def compare(data, followup=False):
    manifest = json.loads((data / "split.json").read_text())
    if manifest["sessions"].get("test") or manifest["accounts"].get("test"):
        raise ValueError("expected a development-only bundle")
    X, metas, split, histories, key = build_dev_dataset(data)
    spec = json.loads(Path(__file__).with_name("fit-spec.json").read_text())["model"]
    accounts = [m["account_id"] for m in metas]
    ledgers = model.load_ledgers(data / "history.json")
    registry = model.load_registry(data / "registry.json")
    rows = {}
    for name, weight, exposure in (("reference", 1, False), ("A5", 5, False), ("A5-exposure", 5, True)):
        if followup and exposure:
            continue
        actions = {"beta": []}
        if not followup:
            actions["isotonic"] = []
        observed = []
        for train, held in GroupKFold(5).split(X, groups=accounts):
            inner = [metas[i] for i in train]
            outer = [metas[i] for i in held]
            fitted = model.train(X[train], inner, split, histories=histories, mandate_key=key,
                                 ledgers=ledgers, registry=registry, fixed_spec=spec, keep_dev_scores=True,
                                 recorded_weight=weight, weight_exposure=exposure, log=lambda *_: None)
            observed.extend(outer)
            beta, probabilities, _ = batch_actions(fitted, X[held], outer)
            actions["beta"].extend(beta)
            if followup:
                if name == "A5":
                    for cap in (40, 60, 100):
                        actions.setdefault(f"cap{cap}", []).extend(bounded_actions(probabilities, outer, cap))
                continue
            scores = fitted.dev_scores
            raw = np.concatenate([scores["val_raw"], scores["train_oof_raw"]])
            idx = np.concatenate([scores["val_index"], scores["train_index"]])
            fitted.cal2 = model._fit_isotonic(raw, np.array([inner[i]["is_fraud"] for i in idx], float))
            actions["isotonic"].extend(batch_actions(fitted, X[held], outer)[0])
        for calibration, predictions in actions.items():
            label = f"{name}-{calibration}"
            rows[label] = summarize(predictions, observed)
            print(label, json.dumps(rows[label]), flush=True)
    return choose_followup(rows) if followup else choose(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--followup", action="store_true", help="compare bounded A5 waivers instead")
    args = parser.parse_args()
    print("Selected", compare(args.data, args.followup))

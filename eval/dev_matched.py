"""Compare A5 against matched training on development accounts only. Never writes a model."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.dev_select import build_dev_dataset
from eval.metrics import class_metrics, cost_summary, fraud_auc
from eval.run import batch_actions
from generator.leakage import check_split
from generator.matched_dev import checked_rows, development_manifest
from kya import model


def role(part, m):
    if part == "val":
        return "matched" if m.get("matched_group") else "original"
    if part != "train":
        raise ValueError("reserved split")
    digest = hashlib.sha256(("cal/" + m["account_id"]).encode()).hexdigest()
    return "val" if not m.get("matched_group") and int(digest[:8], 16) % 5 == 0 else "train"


def signature(events):
    """Relative event times and activity, independent of session, device IDs and token bytes."""
    start = events[0]["ts_ms"]
    rows = [(ev["ts_ms"] - start, ev["type"], ev["page"], ev.get("target"), ev.get("value_len"),
             ev.get("key_phase"), ev.get("key_class"), ev.get("amount_inr"), ev.get("pointer"))
            for ev in model.decision_prefix(events)]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).digest()


def audit(data):
    manifest = development_manifest(data)
    if manifest.get("mode") != "matched-development":
        raise ValueError("expected a matched development export")
    groups, counts, accounts, metas = {}, Counter(), set(), []
    for part, row in checked_rows(data, manifest):
        m = row["meta"]
        metas.append(m)
        bucket = role(part, m)
        counts[bucket, m["source"]] += 1
        accounts.add((bucket, m["account_id"]))
        for kind, key in (("account", m["account_id"]), ("participant", m.get("participant")),
                          ("group", m.get("matched_group")), ("run group", m.get("split_group")),
                          ("activity", signature(row["events"]))):
            if key and groups.setdefault((kind, key), bucket) != bucket:
                raise ValueError(f"{kind} crosses development roles")
    if check_split(manifest, metas):
        raise ValueError("invalid development split")
    print("Sessions", dict(counts), "Accounts", dict(Counter(k for k, _ in accounts)), flush=True)


def summary(actions, probabilities, classes, rows):
    fraud = [m["is_fraud"] for m in rows]
    cost = cost_summary(actions, fraud, [m["amount_inr"] for m in rows])
    metrics = class_metrics([m["agent_class"] for m in rows], classes)
    legit = cost["legit_action_counts"]
    result = {key: cost[key] for key in ("n", "fraud_allowed", "fraud_allowed_inr", "fraud_loss_inr",
                                         "per_1000_sessions_inr", "legit_step_up_rate")}
    result.update(macro_f1=metrics["macro_f1"], confusion=metrics["confusion"],
                  fraud=fraud_auc(fraud, probabilities), step_up=legit["step_up"],
                  severe=legit["hold"] + legit["block"])
    for source in ("consented_human", "real_agent"):
        subset = [a for a, m in zip(actions, rows) if m["source"] == source and not m["is_fraud"]]
        result[source] = subset.count("allow")
        result[source + "_total"] = len(subset)
    return result


def select(results):
    base = results["A"]
    risks = ("fraud_allowed", "fraud_allowed_inr", "fraud_loss_inr", "per_1000_sessions_inr", "step_up", "severe")
    def eligible(row):
        return (all(row[s][k] <= base[s][k] for s in ("original", "matched") for k in risks)
                and all(row["original"][k] >= base["original"][k]
                        for k in ("macro_f1", "consented_human", "real_agent")))
    return max((name for name in ("A", "B", "C") if eligible(results[name])),
               key=lambda name: results[name]["matched"]["macro_f1"])


def compare(data):
    audit(data)
    X, metas, split, histories, key = build_dev_dataset(data)
    roles = np.array([role(split[m["session_id"]], m) for m in metas])
    spec = json.loads(Path(__file__).with_name("fit-spec.json").read_text())["model"]
    results = {}
    for name in ("A", "B", "C"):
        idx = [i for i, m in enumerate(metas) if roles[i] in ("train", "val")
               and (name != "A" or not m.get("matched_group"))]
        inner = [metas[i] for i in idx]
        assignments = {metas[i]["session_id"]: roles[i] for i in idx}
        fitted = model.train(X[idx], inner, assignments, histories=histories, mandate_key=key,
                             registry=model.load_registry(data / "registry.json"),
                             ledgers=model.load_ledgers(data / "history.json"), recorded_weight=5,
                             fixed_spec=spec, class_method="no_mandate_use" if name == "C" else "reference",
                             log=lambda *_: None)
        fitted.info["step_up_waiver"] = dict(min_step_up_p=.01, max_waived_loss_inr=100.)
        results[name] = {}
        for side in ("original", "matched"):
            ev = np.flatnonzero(roles == side)
            rows = [metas[i] for i in ev]
            metrics = summary(*batch_actions(fitted, X[ev], rows), rows)
            results[name][side] = metrics
            print(name, side, json.dumps(metrics), flush=True)
    print("Selected", select(results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    compare(parser.parse_args().data)

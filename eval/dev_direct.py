"""Compare opt-in stage-two models on an isolated matched development export."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from demo.public import digest
from eval.metrics import cost_summary
from eval.run import batch_actions
from generator.matched_dev import checked_rows, development_manifest
from kya.checkout import TransferRisk, fit_transfer_risk
from kya.model import KYAModel, decision_prefix

CAPS = (500, 3000, 10000)
BASE_SHA = "b354edafa54cb641662300afa0815fb576ae0e782c8acf2b3cd3b50c04fe5db9"


def views(model, row):
    m = row["meta"]
    prefix = decision_prefix(row["events"])
    server = [e for e in prefix if e.get("source") == "server"]
    txns = [e for e in prefix if e["type"] in ("txn_initiate", "txn_confirm", "mandate_present")]
    for name, events in (
        ("full", prefix),
        ("server", server),
        ("transaction", txns),
        ("server-history", server if not m.get("matched_group") else []),
        ("transaction-history", txns if not m.get("matched_group") else []),
    ):
        if not events:
            continue
        st = model.new_state(m["account_id"])
        if name in ("server", "transaction"):
            st.history = None
        amount = 0
        for event in events:
            st.update(event)
            if event["type"] == "txn_initiate":
                amount += event.get("amount_inr") or 0
        yield name, st.vector(), dict(m, decision_amount_inr=amount, mandate_codes=st.reason_codes(),
                                      paid_transfer=st.paid_transfer, bare_transfer=st.bare_transfer)


def metrics(actions, base, metas):
    cost = cost_summary(actions, [m["is_fraud"] for m in metas], [m["amount_inr"] for m in metas])
    stats = {k: cost[k] for k in ("fraud_allowed", "fraud_allowed_inr", "fraud_loss_inr", "total_inr")}
    stats["new_fraud"] = sum(a == "allow" and b != "allow" and bool(m["is_fraud"])
                             for a, b, m in zip(actions, base, metas))
    for group, include in (("legit", lambda m: True), ("human", lambda m: m["agent_class"] == "human"),
                           ("consented", lambda m: m["source"] == "consented_human"),
                           ("agent", lambda m: m["agent_class"] == "llm_agent")):
        subset = [a for a, m in zip(actions, metas) if not m["is_fraud"] and include(m)]
        stats[group] = subset.count("allow")
        stats[group + "_total"] = len(subset)
    return stats


def select(results):
    ref = results[0]
    gains = {0: 0}
    for option, rows in results.items():
        if any(r["new_fraud"] or r["fraud_loss_inr"] > ref[k]["fraud_loss_inr"]
               or r["total_inr"] > ref[k]["total_inr"] or r["legit"] < ref[k]["legit"]
               for k, r in rows.items()):
            continue
        gains[option] = sum(r["human"] - ref[k]["human"] for k, r in rows.items() if k.startswith("original/"))
    return max(gains, key=lambda option: (gains[option], -option))


def compare(model, data):
    manifest = development_manifest(data)
    if manifest.get("mode") != "matched-development":
        raise ValueError("expected matched development export")
    profiles = fit_transfer_risk(((row["meta"], decision_prefix(row["events"]))
                                  for part, row in checked_rows(data, manifest) if part == "train"), CAPS)
    cohort = profiles.get(500)
    if 10000 not in profiles or not cohort:
        raise ValueError("insufficient supported cohorts")
    micro = TransferRisk(250, cohort.accounts, max(.1, cohort.upper_risk))
    print("Fitted", profiles, flush=True)
    groups = {}
    for part, row in checked_rows(data, manifest):
        if part == "val":
            source = "matched" if row["meta"].get("matched_group") else "original"
            for name, x, meta in views(model, row):
                groups.setdefault(f"{source}/{name}", []).append((x, meta))
    if len(groups) != 8:
        raise ValueError("missing validation slice")
    options = [(0, False), (500, False), (500, True), (3000, False), (3000, True)]
    results = {i: {} for i in range(len(options))}
    candidate = copy.copy(model)
    print("Options", dict(enumerate(options)), flush=True)
    for group, rows in sorted(groups.items()):
        x, metas = zip(*rows)
        X = np.asarray(x)
        for option, scores in results.items():
            candidate.ledger_limit, use_micro = options[option]
            candidate.transfer_risk = profiles[10000] if option else None
            candidate.bare_risk = micro if use_micro else None
            actions, _, _ = batch_actions(candidate, X, metas)
            if option == 0:
                base = actions
            scores[group] = metrics(actions, base, metas)
            print(group, option, json.dumps(scores[group]), flush=True)
    winner = select(results)
    print("Selected", winner)
    if winner:
        from demo.challenge import scenario
        baseline = copy.copy(model)
        model.transfer_risk = profiles[10000]
        model.ledger_limit, use_micro = options[winner]
        model.info["ledger_limit"] = model.ledger_limit
        if use_micro:
            model.bare_risk = micro
            model.info["bare_risk"] = asdict(micro)
        for kind, amount in (("sparse", 250), ("human", 6000)):
            events = scenario(kind, 0)
            events[-1]["amount_inr"] = amount
            if model.score(events).action != baseline.score(events).action:
                raise ValueError("stress case changed; refusing export")
        model.info.update(profile="direct-development", transfer_risk=asdict(model.transfer_risk))
    return winner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="new private development directory")
    args = parser.parse_args()
    if digest(args.model) != BASE_SHA:
        parser.error("expected the registered A5 model")
    model = KYAModel.load(args.model)
    profile = compare(model, args.data)
    if profile and args.out:
        args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
        print("Model SHA-256", digest(model.save(args.out / "model.joblib")))


if __name__ == "__main__":
    main()

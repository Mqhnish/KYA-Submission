"""Development-only bank recovery study. Require a matched train/validation export."""
import argparse
import json
from pathlib import Path

import numpy as np

from demo.gate import recovery_limit
from demo.public import digest
from eval.metrics import cost_summary
from eval.run import batch_actions
from generator.matched_dev import checked_rows, development_manifest
from kya.policy import AUTOMATION_SIGNALS
from kya.model import KYAModel, decision_prefix

CAPS = (0, 500, 3000, 10000)


def study(model, data, bank_only=False):
    manifest = development_manifest(data)
    if manifest.get("mode") != "matched-development":
        raise ValueError("expected matched development only")
    groups = {}
    for part, row in checked_rows(data, manifest):
        if part != "val":
            continue
        m = row["meta"]
        source = "matched" if m.get("matched_group") else "original"
        full = list(decision_prefix(row["events"]))
        for view in ("full", "sparse"):
            events = full
            state = model.new_state(m["account_id"])
            if view == "sparse":
                events = [e for e in full if e["type"] in
                          ("txn_initiate", "txn_confirm", "mandate_present")]
                if bank_only:
                    events = [e for e in full if e.get("source") == "server"]
                if not events:
                    continue
                state.history = None
            amount = 0
            for event in events:
                state.update(event)
                if event["type"] == "txn_initiate":
                    amount += event.get("amount_inr") or 0
            codes = state.reason_codes()
            limit = recovery_limit(events, state.features(), codes, bank_only=bank_only)
            if view == "full":
                original_signals = state.features()
            elif any(e.get("agent_id") or e.get("mandate") for e in full):
                limit = float("inf")
            else:
                if (any(original_signals[k] > 0 for k in AUTOMATION_SIGNALS
                        if not (bank_only and k == "api_calls_without_page_view" and not original_signals["page_views"]))
                        or original_signals["distinct_user_agents"] > 1):
                    limit = float("inf")
            meta = dict(m, decision_amount_inr=amount, mandate_codes=codes)
            groups.setdefault((source, view), []).append((state.vector(), meta, limit))
    prompts = ((500, .10), (500, .25), (1000, .10))
    saved = dict.fromkeys(prompts, 0)
    original = dict.fromkeys(prompts, 0)
    rejected = set()
    eligible = set(CAPS)
    reductions = dict.fromkeys(CAPS, 0)
    if len(groups) != 4:
        raise ValueError("missing validation slice")
    for group, rows in groups.items():
        x, metas, limits = zip(*rows)
        base, probabilities, _ = batch_actions(model, np.asarray(x), metas)
        for candidate in prompts:
            ceiling, risk = candidate
            changed = [m for m, a, lim, p in zip(metas, base, limits, probabilities)
                       if a == "step_up" and lim <= ceiling and p < risk]
            fraud = sum(m["is_fraud"] for m in changed)
            if fraud:
                rejected.add(candidate)
            saved[candidate] += len(changed) - fraud
            if group[0] == "original":
                original[candidate] += len(changed) - fraud
            print("Prompt", *group, candidate, "legit", len(changed) - fraud, "fraud", fraud)
        for cap in CAPS:
            actions = ["step_up" if lim <= cap and a in ("hold", "block") else a for lim, a in zip(limits, base)]
            cost = cost_summary(actions, [m["is_fraud"] for m in metas], [m["amount_inr"] for m in metas])
            if cap == 0:
                ref = cost
            if any(cost[k] > ref[k] for k in ("fraud_allowed", "fraud_loss_inr", "total_inr")):
                eligible.discard(cap)
            reductions[cap] += cost["legit_action_counts"]["step_up"] - ref["legit_action_counts"]["step_up"]
            print(*group, cap, json.dumps({k: cost[k] for k in ("legit_action_counts", "fraud_allowed",
                                                               "fraud_loss_inr", "total_inr")}))
    print("Prompt winner", max((c for c in prompts if original[c] and c not in rejected),
                               key=saved.get, default=None))
    print("Selected", max(eligible, key=lambda c: (reductions[c], -c)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--bank-only", action="store_true")
    args = parser.parse_args()
    if digest(args.model) != "b354edafa54cb641662300afa0815fb576ae0e782c8acf2b3cd3b50c04fe5db9":
        parser.error("expected the registered A5 model")
    study(KYAModel.load(args.model), args.data, args.bank_only)

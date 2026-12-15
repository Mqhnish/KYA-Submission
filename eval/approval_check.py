"""Compare public profiles on generated development accounts only."""
import copy
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from demo.public import public_risk
from demo.challenge import COUNTS, scenario
from eval.dev_direct import metrics, views
from eval.run import batch_actions
from generator.dataset import write_dataset
from generator.matched_dev import checked_rows, development_manifest
from kya import model


def generate(path, seed):
    write_dataset(path, seed=seed, scale=.4, development_only=True,
                  assignments_path=path / "no-participants.json")


def validation(base, data, profiles):
    context = copy.copy(base)
    context.histories = model.load_histories(data / "history.json")
    context.ledgers = model.load_ledgers(data / "history.json")
    context.registry = model.load_registry(data / "registry.json")
    groups = defaultdict(list)
    for part, row in checked_rows(data, development_manifest(data)):
        if part == "val":
            for name, x, meta in views(context, row):
                groups[name].append((x, meta))
    if len(groups) != 5:
        raise ValueError("Missing validation view")
    gains = dict.fromkeys(profiles, 0)
    for name, rows in sorted(groups.items()):
        x, meta = zip(*rows)
        matrix = np.asarray(x)
        ref = batch_actions(base, matrix, meta)[0]
        before = metrics(ref, ref, meta)
        for cap, candidate in profiles.items():
            actions = batch_actions(candidate, matrix, meta)[0]
            after = metrics(actions, ref, meta)
            delta = after["human"] - before["human"]
            print(data.name, name, cap, "humans", before["human"], after["human"], after["human_total"],
                  "fraud", before["fraud_allowed"], after["fraud_allowed"], "new", after["new_fraud"],
                  "cost delta", round(after["total_inr"] - before["total_inr"], 2))
            if (after["new_fraud"] or after["fraud_loss_inr"] > before["fraud_loss_inr"]
                    or after["total_inr"] > before["total_inr"] or after["legit"] < before["legit"]):
                gains.pop(cap, None)
            if cap in gains:
                gains[cap] += delta
    return gains


def main(root, partial=False, agreement=False):
    data = root / "public"
    generate(data, 831641)
    base = model.train_from_data(data, None)
    risk = public_risk(data)
    print(risk)
    candidates = {}
    if partial:
        from demo.public import fit_partial
        base.transfer_risk = risk
        base.bare_risk = replace(risk, cap=1000)
        base.ledger_limit = 0
        classifier = fit_partial(data, base)
        for cap in (1000, 5000, 10000):
            candidate = copy.copy(base)
            candidate.partial_model = classifier
            candidate.partial_limit = cap
            candidates[cap] = candidate
    else:
        for cap in (250, 1000, 3000):
            candidate = copy.copy(base)
            candidate.transfer_risk = risk
            candidate.bare_risk = replace(risk, cap=cap)
            candidates[cap] = candidate
    if agreement:
        from demo.public import fit_agreement
        v2 = base
        base = candidates[10000]
        candidate = copy.copy(base)
        candidate.agreement_model = fit_agreement(base)
        candidates = {10000: candidate}
        if not validation(v2, data, candidates):
            raise SystemExit("Failed v2 comparison")
    gains = validation(base, data, candidates)
    for kind in ("human", "sparse", "redirect", "mandate"):
        cases = [scenario(kind, i) for i in range(COUNTS[kind])]
        ref = [base.score(e).action for e in cases]
        for cap, candidate in candidates.items():
            acts = [candidate.score(e).action for e in cases]
            print(kind, cap, ref.count("allow"), acts.count("allow"))
            if kind in ("redirect", "mandate") or (agreement and kind == "human"):
                failed = acts != ref
            else:
                failed = acts.count("allow") <= ref.count("allow")
            if failed:
                gains.pop(cap, None)
    if not gains:
        raise SystemExit("No eligible candidate")
    cap = max(gains, key=lambda c: (gains[c], -c))
    print("Selected", cap)
    seeds = (917101, 917103, 917105) if partial else (913421, 913423)
    for seed in ((918301, 918303, 918305) if agreement else seeds):
        data = root / str(seed)
        generate(data, seed)
        if agreement and not validation(v2, data, candidates):
            raise SystemExit("Failed fresh v2 comparison")
        if not validation(base, data, {cap: candidates[cap]}):
            raise SystemExit("Failed independent safety check")

    # Additional scripted cases, separate from candidate selection and real browser runs.
    for kind in ("delegated", "handoff", "redirect", "mandate"):
        counts = Counter()
        for i in range(1000, 1250):
            events = scenario(kind, i)
            action = candidates[cap].score(events).action
            if action != base.score(events).action:
                raise SystemExit(f"Changed agent decision for {kind} {i}")
            if kind in ("redirect", "mandate") and action not in ("hold", "block"):
                raise SystemExit(f"Unsafe decision for {kind} {i}")
            counts[action] += 1
        print(kind, dict(counts))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="compare partial-session models against v2")
    parser.add_argument("--agreement", action="store_true", help="check second model against v2 and partial")
    args = parser.parse_args()
    with TemporaryDirectory() as root:
        main(Path(root), args.partial or args.agreement, args.agreement)

"""Compare two saved KYA results without loading a model or session data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MISSING = "not in this run"


def cell(read):
    """Keep absent or undefined observations distinct from measured zeros."""
    try:
        return read()
    except (KeyError, TypeError, IndexError):
        return MISSING


def classed_human(group):
    confusion = group["class"]["confusion"]
    labels = confusion["labels"]
    if "human" not in labels:
        return MISSING
    i = labels.index("human")
    return f"{confusion['rows_true_cols_pred'][i][i]:,} of {group['class']['per_class']['human']['support']:,}"


def compare(a, b, a_label, b_label):
    columns = ["Metric", a_label, b_label, "Rule baseline (from file a)", "Test set size (a / b)"]
    rows = []

    def add(label, read, group="all_test", *, size=None, policy=True, rule=None):
        if size is None:
            size = lambda r: r["dataset"]["test_slice_sizes"][group]

        def value(r):
            return read(r["policies"]["kya"][group]) if policy else read(r)

        if policy:
            baseline = cell(lambda: read(a["policies"]["rule_policy"][group]))
        else:
            baseline = cell(lambda: rule(a)) if rule else MISSING
        sizes = " / ".join(cell(lambda: format(size(r), ",")) for r in (a, b))
        rows.append([label, cell(lambda: value(a)), cell(lambda: value(b)), baseline, sizes])

    def macro(p):
        return f"{p['class']['macro_f1']:.3f}"

    def roc(p):
        return f"{p['fraud']['roc_auc']:.3f}"

    add("Class macro-F1 (all test)", macro)
    add("Macro-F1, hard mode", macro, "hard_mode")
    add("Fraud ROC-AUC", roc)
    add("Fraud PR-AUC", lambda p: f"{p['fraud']['pr_auc']:.3f}")
    add("ROC-AUC on unseen configurations", roc, "unseen_config")
    add("Expected cost per 1,000 sessions", lambda p: f"₹{p['cost']['per_1000_sessions_inr']:,.0f}")
    add("Expected cost per 1,000 sessions, re-weighted to 1% fraud",
        lambda p: f"₹{p['cost']['per_1000_at_0.01_fraud_inr']:,.0f}")
    add("Legitimate step-up rate", lambda p: f"{p['cost']['legit_step_up_rate']:.1%}")
    add("Legitimate holds + blocks per 1,000 sessions",
        lambda r: f"{r['rigour']['bootstrap']['all']['intervals']['legit_hold_block_per_1000']['estimate']:.6g}",
        policy=False)
    for percentile in ("p50", "p95"):
        add(f"{percentile} scoring latency",
            lambda r: f"{r['latency']['score_full_session'][percentile + '_ms']:.2f} ms", policy=False)
    add("Share of decisions with reason codes", lambda r: f"{r['reasons']['share']:.1%}", policy=False)
    add("Consented humans, sessions", lambda p: f"{p['class']['n']:,}", "consented_humans")
    add("Consented humans, classed human", classed_human, "consented_humans")

    def legitimate(p):
        cost = p["cost"]
        return f"{cost['legit_action_counts']['allow']:,} of {cost['legit_sessions']:,}"

    add("Consented humans, allowed", legitimate, "consented_humans")
    add("Real agent runs, legitimate allowed", legitimate, "real_agents",
        size=lambda r: r["policies"]["kya"]["real_agents"]["cost"]["legit_sessions"])
    add("Real agent runs, fraudulent allowed",
        lambda p: f"{p['cost']['fraud_allowed']:,} of {p['fraud']['n_fraud']:,}", "real_agents",
        size=lambda r: r["policies"]["kya"]["real_agents"]["fraud"]["n_fraud"])

    def gaming(r):
        return r["mandate_attacks"]["mandate_gaming"]

    add("Mandate gaming allowed", lambda r: f"{gaming(r)['allowed']:,} of {gaming(r)['n']:,}",
        size=lambda r: gaming(r)["n"], policy=False,
        rule=lambda r: f"{gaming(r)['rule_policy_actions']['allow']:,} of {gaming(r)['n']:,}")
    return {"columns": columns, "rows": rows}


def markdown(table):
    def line(fields):
        escaped = [s.replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ") for s in fields]
        return "| " + " | ".join(escaped) + " |"

    return "\n".join([line(table["columns"]), line(["---"] * 5), *map(line, table["rows"])])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", type=Path, required=True)
    parser.add_argument("--b", type=Path, required=True)
    parser.add_argument("--a-label", default="13 Dec")
    parser.add_argument("--b-label", default="Round 2b")
    parser.add_argument("--out", type=Path, help="write to this file instead of stdout")
    parser.add_argument("--json", action="store_true", help="emit JSON columns and rows instead of Markdown")
    args = parser.parse_args(argv)
    if args.out and args.out.resolve() in (args.a.resolve(), args.b.resolve()):
        parser.error("--out must differ from both inputs")
    inputs = []
    for path in (args.a, args.b):
        try:
            result = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        if not isinstance(result, dict):
            parser.error(f"{path}: expected a JSON object")
        inputs.append(result)
    table = compare(*inputs, args.a_label, args.b_label)
    output = json.dumps(table, ensure_ascii=False, indent=2) if args.json else markdown(table)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    else:
        print(output)


if __name__ == "__main__":
    main()

"""Fill saved-results placeholders without loading sessions or running evaluation."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys


# Exact JSON paths (without "results.") override name-based inference.
# Supported kinds: share, metric, latency, rupees, count, boolean, text, decimal3.
FORMAT_OVERRIDES = {
    "settings.accessible_friction": "boolean",
    "rigour.bootstrap.all.intervals.legit_hold_block_per_1000.estimate": "decimal3",
}
PLACEHOLDER = re.compile(r"\{\{([^{}]*?)\}\}")
MISSING = object()


def lookup(results: object, path: str) -> object:
    value = results
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return MISSING
        value = value[key]
    return value


def infer_kind(path: str, value: object) -> str:
    if path in FORMAT_OVERRIDES:
        return FORMAT_OVERRIDES[path]
    leaf = path.rsplit(".", 1)[-1].lower()
    if isinstance(value, bool):
        return "boolean"
    if leaf.endswith("_inr") or leaf in {"cost", "exposure", "amount", "rupees"}:
        return "rupees"
    if leaf.endswith("_ms") or "latency" in path.split("."):
        return "latency"
    if any(token in leaf.split("_") for token in ("f1", "recall", "auc")):
        return "metric"
    if leaf in {"share", "rate"} or leaf.endswith(("_share", "_rate")):
        return "share"
    if (leaf in {"n", "sessions", "count", "fraud_allowed"}
            or leaf.endswith(("_count", "_sessions"))
            or path.startswith("dataset.coverage.")):
        return "count"
    if isinstance(value, int):
        return "count"
    if isinstance(value, float):
        return "count" if value.is_integer() else "decimal3"
    return "text"


def format_value(path: str, value: object) -> str:
    kind = infer_kind(path, value)
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ValueError("expected a boolean")
        return "enabled" if value else "disabled"
    if kind == "text":
        if not isinstance(value, str):
            raise ValueError("expected a scalar value")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("expected a finite number")
    if kind == "share":
        return f"{value * 100:.1f}%"
    if kind in {"metric", "decimal3"}:
        return f"{value:.3f}"
    if kind == "latency":
        return f"{value:.2f}"
    if kind == "count":
        if int(value) != value:
            raise ValueError("expected an integer count")
        return str(int(value))
    if kind == "rupees":
        sign = "-" if value < 0 else ""
        whole, fraction = f"{abs(value):.2f}".split(".")
        tail = whole[-3:]
        head = whole[:-3]
        groups = []
        while head:
            groups.insert(0, head[-2:])
            head = head[:-2]
        return f"{sign}₹{','.join(groups + [tail])}.{fraction}"
    raise ValueError(f"unknown format kind: {kind}")


def render(report: str, results: object) -> tuple[str, list[str], list[str]]:
    """Return filled text, per-occurrence audit lines and unresolved audit lines."""
    audit = []
    unresolved = []

    def replace(match: re.Match) -> str:
        name = match.group(1).strip()
        line = report.count("\n", 0, match.start()) + 1
        replacement = match.group(0)
        if name.startswith("results."):
            path = name[len("results."):]
            value = lookup(results, path)
            if value is MISSING:
                status = "missing"
            elif value is None:
                status = "null"
            else:
                try:
                    replacement = format_value(path, value)
                    # The report already prefixes one exposure placeholder with ₹.
                    if "₹" in replacement and report[:match.start()].endswith("₹"):
                        replacement = replacement.replace("₹", "", 1)
                    status = "present"
                except ValueError as exc:
                    status = f"invalid ({exc})"
        else:
            status = "TODO (manual freeze record)" if name.startswith("TODO:") else "unknown placeholder"
        entry = f"line {line}: {match.group(0)} — {status}"
        audit.append(entry)
        if status != "present":
            unresolved.append(entry)
        return replacement

    filled = PLACEHOLDER.sub(replace, report)
    return filled, audit, unresolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path("report/REPORT.md"))
    parser.add_argument("--results", type=Path, default=Path("eval/results.json"))
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--out", type=Path, default=Path("report/REPORT.filled.md"))
    output.add_argument("--in-place", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    parser.add_argument("--check", action="store_true", help="list every placeholder; write nothing")
    args = parser.parse_args(argv)
    destination = args.report if args.in_place else args.out
    try:
        report = args.report.read_text(encoding="utf-8")
        results = json.loads(args.results.read_text(encoding="utf-8"))
        filled, audit, unresolved = render(report, results)
        if args.check:
            print("\n".join(audit))
            return int(bool(unresolved) and not args.allow_missing)
        for entry in unresolved:
            print(entry, file=sys.stderr)
        if unresolved and not args.allow_missing:
            return 1
        if not args.in_place and (
            destination.resolve() == args.report.resolve()
            or destination.resolve() == Path("report/REPORT.md").resolve()
        ):
            parser.error("overwriting the report requires --in-place")
        if destination.resolve() == args.results.resolve():
            parser.error("output must not overwrite the results file")
        destination.write_text(filled, encoding="utf-8")
    except (OSError, ValueError) as exc:
        print(f"fill_report: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

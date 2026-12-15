"""`make freezecheck`: the facts the freeze record needs, gathered from the checkout (task M8).

Prints, and writes to eval/freeze_check.json:
- the commit, the branch, and whether the working tree is clean;
- remote branches whose commits are not all in origin/finals (stacked-PR losses, see #31);
- the data fingerprint of the benchmark bundle (data/) and of the development bundle (data/dev), if present;
- whether every development session is in the benchmark bundle, compared by SHA-1 of each raw line (no session is
  parsed or printed, so test-split sessions are never loaded);
- the SHA-256 of models/kya_model.joblib and the data fingerprint stored in it;
- every serving switch whose value the freeze has to record.

It never trains, scores or reads a test session's contents.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from kya import features, policy
from kya.model import DATA_DIR, MODEL_PATH, data_fingerprint

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "eval" / "freeze_check.json"
DEV_DIR = ROOT / "data" / "dev"


def _git(*args: str) -> str:
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _line_hashes(path: Path) -> set[str]:
    with path.open("rb") as fh:
        return {hashlib.sha1(line.rstrip(b"\r\n")).hexdigest() for line in fh if line.strip()}


def dev_sessions_in_benchmark(bench_dir: Path, dev_dir: Path) -> dict:
    """How many development-bundle lines appear byte for byte in the benchmark bundle."""
    dev, bench = dev_dir / "sessions.jsonl", bench_dir / "sessions.jsonl"
    if not (dev.exists() and bench.exists()):
        return {"checked": False, "reason": "a bundle is missing"}
    d = _line_hashes(dev)
    return {"checked": True, "dev_sessions": len(d), "found_in_benchmark": len(d & _line_hashes(bench)),
            "all_found": d <= _line_hashes(bench)}


def switches() -> dict:
    return {
        "kya.policy.MIN_STEP_UP_P": policy.MIN_STEP_UP_P,
        "kya.policy.MAX_WAIVED_LOSS_INR": policy.MAX_WAIVED_LOSS_INR,
        "kya.policy.MANDATE_GAMING_P_FLOOR": policy.MANDATE_GAMING_P_FLOOR,
        "kya.policy.GAMING_CAP_UTILISATION": policy.GAMING_CAP_UTILISATION,
        "kya.policy.ACCESSIBLE_FRICTION": policy.ACCESSIBLE_FRICTION,
        "kya.policy.CADENCE_ONLY_HUMAN_PRINCIPALS": policy.CADENCE_ONLY_HUMAN_PRINCIPALS,
        "kya.features.MANDATE_COUNTER_SCOPE": features.MANDATE_COUNTER_SCOPE,
    }


def model_facts(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        return {"present": False}
    from kya.model import KYAModel

    info = getattr(KYAModel.load(path), "info", {}) or {}
    return {"present": True, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "data_fingerprint": info.get("data_fingerprint")}


def gather(bench_dir: Path = DATA_DIR, dev_dir: Path = DEV_DIR, model_path: Path = MODEL_PATH) -> dict:
    unmerged = []
    for b in _git("branch", "-r", "--no-merged", "origin/finals").splitlines():
        b = b.strip()
        if b and "->" not in b and _git("log", "--no-merges", "--oneline", f"origin/finals..{b}"):
            unmerged.append(b)
    facts = {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "tree_clean": _git("status", "--porcelain", "--untracked-files=no") == "",
        "branches_with_unmerged_commits": unmerged,
        "benchmark_fingerprint": data_fingerprint(bench_dir) if (bench_dir / "split.json").exists() else None,
        "development_fingerprint": data_fingerprint(dev_dir) if (dev_dir / "split.json").exists() else None,
        "dev_in_benchmark": dev_sessions_in_benchmark(bench_dir, dev_dir),
        "model": model_facts(model_path),
        "switches": switches(),
    }
    m = facts["model"]
    facts["model_matches_benchmark"] = bool(m.get("present") and facts["benchmark_fingerprint"]
                                            and m.get("data_fingerprint") == facts["benchmark_fingerprint"])
    return facts


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m eval.freeze_check")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--dev", type=Path, help="development bundle (default: dev under --data)")
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--out-json", type=Path, default=OUT)
    args = ap.parse_args(argv)
    if args.out_json.resolve() == OUT.resolve() and (
            args.data.resolve() != DATA_DIR.resolve() or args.model.resolve() != MODEL_PATH.resolve()
            or (args.dev and args.dev.resolve() != DEV_DIR.resolve())):
        ap.error("set a separate --out-json for a different freeze check")
    facts = gather(args.data, args.dev or args.data / "dev", args.model)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(facts, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(facts, indent=2))
    problems = []
    if not facts["tree_clean"]:
        problems.append("working tree has uncommitted changes")
    if facts["branches_with_unmerged_commits"]:
        problems.append("remote branches hold commits missing from origin/finals")
    if facts["dev_in_benchmark"].get("checked") and not facts["dev_in_benchmark"]["all_found"]:
        problems.append("development sessions missing from the benchmark bundle")
    if not facts["model_matches_benchmark"]:
        problems.append(f"{args.model} was not trained on the benchmark bundle in {args.data}")
    print("\n" + ("NOT READY TO FREEZE:\n- " + "\n- ".join(problems) if problems else "Ready to freeze."))


if __name__ == "__main__":
    main()

"""Persisted participant assignments: the split each consented participant's sessions go to (task F03).

    python -m generator.humans.assign P01 P02 ... [--train-only P01 ...] [--file generator/humans/assignments.json]

The session runner assigns participants as they are recruited, before their sessions are ingested, and commits the
file. It holds participant codes only; the code-to-name register stays on paper. `make data` reads it and refuses
recordings from a participant who has no assignment, so a split is never chosen after seeing a session.

Rules (docs/DATA.md, "Fresh test split", decision 6):
- A participant's split never changes once written. Adding people never moves anyone already assigned.
- `--train-only` codes (pilots, team members) go to train: they know the system, so they are not honest test users.
- Everyone else is placed 50/20/30 (train/val/test). Each call shuffles its new codes with the stream
  `kya-recorded-split/<seed>/<batch>` and gives each code, in that order, the split furthest below its 50/20/30
  share of the shuffled participants so far. Batches of any size keep the overall mix close to 50/20/30.

File format: {"P07": {"split": "test", "how": "shuffle", "batch": 1}, "P01": {"split": "train", "how": "train_only",
"batch": 1}, ...}.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Iterable

SPLITS = ("train", "val", "test")
SHARES = {"train": 0.50, "val": 0.20, "test": 0.30}
DEFAULT_FILE = Path(__file__).resolve().parent / "assignments.json"
DEFAULT_SEED = 2026  # the production seed (generator.dataset.DEFAULT_SEED); tests pass their own


def _check_code(code: str) -> str:
    if not re.fullmatch(r"P\d{2,3}", code):
        raise ValueError(f"not a participant code: {code!r}")
    return code


def load(path: str | Path = DEFAULT_FILE) -> dict[str, dict]:
    """The persisted assignments, or {} when the file does not exist yet."""
    p = Path(path)
    if not p.exists():
        return {}
    data = json.loads(p.read_text(encoding="utf-8"))
    for code, rec in data.items():
        _check_code(code)
        if rec.get("split") not in SPLITS:
            raise ValueError(f"{path}: {code} has no valid split: {rec!r}")
    return data


def assign(existing: dict[str, dict], codes: Iterable[str], train_only: Iterable[str] = (),
           seed: int = DEFAULT_SEED) -> dict[str, dict]:
    """existing plus the new codes, each with a split. Codes already assigned keep theirs, even if listed again."""
    out = {c: dict(r) for c, r in existing.items()}
    pinned = {_check_code(c) for c in train_only}
    new = sorted({_check_code(c) for c in codes} | pinned)
    new = [c for c in new if c not in out]
    if not new:
        return out
    batch = 1 + max((r.get("batch", 0) for r in out.values()), default=0)
    for c in new:
        if c in pinned:
            out[c] = {"split": "train", "how": "train_only", "batch": batch}
    rest = [c for c in new if c not in pinned]
    random.Random(f"kya-recorded-split/{seed}/{batch}").shuffle(rest)
    counts = {k: sum(1 for r in out.values() if r["split"] == k and r.get("how") == "shuffle") for k in SPLITS}
    for c in rest:
        n = sum(counts.values()) + 1
        k = max(SPLITS, key=lambda s: SHARES[s] * n - counts[s])  # ties go to the first in SPLITS
        counts[k] += 1
        out[c] = {"split": k, "how": "shuffle", "batch": batch}
    return out


def save(path: str | Path, assignments: dict[str, dict]) -> None:
    Path(path).write_text(json.dumps(assignments, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def splits_for(participants: Iterable[str], assignments: dict[str, dict]) -> dict[str, str]:
    """Participant -> split from the persisted file. Raises if any participant has none."""
    codes = sorted(set(participants))
    missing = [c for c in codes if c not in assignments]
    if missing:
        raise ValueError(f"no persisted split for {', '.join(missing)}: run "
                         "`python -m generator.humans.assign <codes>` and share generator/humans/assignments.json through the team drive")
    return {c: assignments[c]["split"] for c in codes}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m generator.humans.assign", description=__doc__.splitlines()[0])
    ap.add_argument("codes", nargs="*", help="participant codes to add (P07 ...)")
    ap.add_argument("--train-only", action="append", default=[], metavar="P01",
                    help="pilot or team member: always train")
    ap.add_argument("--file", type=Path, default=DEFAULT_FILE, help="assignments file (git-ignored; shared through the team drive)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    before = load(args.file)
    after = assign(before, args.codes, args.train_only, args.seed)
    save(args.file, after)
    added = sorted(set(after) - set(before))
    counts = {k: sum(1 for r in after.values() if r["split"] == k) for k in SPLITS}
    print(f"added {len(added)} participant(s); totals " + ", ".join(f"{k} {n}" for k, n in counts.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())

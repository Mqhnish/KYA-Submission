"""python -m generator [--out data] [--seed 2026] [--scale 1.0] [--no-validate]"""

from __future__ import annotations

import argparse
import time

from .dataset import DEFAULT_SEED, write_dataset


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m generator", description=__doc__)
    ap.add_argument("--out", default=None)
    ap.add_argument("--development-only", action="store_true", help="generate train/val only (default out: data/dev)")
    ap.add_argument("--recorded-dir", help="ingested recordings directory; in development mode this must be train/val only")
    ap.add_argument("--assignments", help="persisted participant assignment file")
    ap.add_argument("--real-runs", help="collected benchmark real-agent sessions file")
    ap.add_argument("--manifest", help="benchmark real-agent run manifest")
    ap.add_argument("--real-split", choices=("test", "account"), default="test",
                    help="real-agent runs: all in test (default), or whole run accounts split across train/val/test")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every session count (default 1.0, ~6,000)")
    ap.add_argument("--no-validate", action="store_true", help="skip kya.schema validation of every session")
    args = ap.parse_args(argv)
    t = time.perf_counter()
    args.out = args.out or ("data/dev" if args.development_only else "data")
    try:
        summary = write_dataset(args.out, args.seed, args.scale, validate=not args.no_validate,
                                recorded_dir=args.recorded_dir, assignments_path=args.assignments,
                                real_runs_path=args.real_runs, manifest_path=args.manifest,
                                development_only=args.development_only, real_split=args.real_split)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    if args.development_only:
        print("Development bundle: train/val only. Synthetic holdout and real-agent runs excluded. "
              + ("Explicit train/val recordings included." if args.recorded_dir else "Human recordings omitted."))
    print(f"wrote {summary['sessions']} sessions, {summary['events']} events to {args.out}/ "
          f"in {time.perf_counter() - t:.1f} s")
    for split, counts in summary["counts"].items():
        print(f"  {split}: {counts}")


if __name__ == "__main__":
    main()

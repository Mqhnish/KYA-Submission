"""Latency benchmark of the scoring path, in-process on this machine's CPU.

    make bench        # python -m eval.bench

score(): each run scores one full test session from scratch (feature state, both models, TreeSHAP, policy,
reasons). incremental: each run is one IncrementalScorer.update() on the next event of a session. Timings use
time.perf_counter around the call, after warm-up runs that are not counted.
"""

from __future__ import annotations

import platform
import time
from typing import Sequence

from eval.metrics import percentiles


def machine() -> dict:
    import os

    return {"platform": platform.platform(), "processor": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(), "python": platform.python_version()}


def bench_score(model, sessions: Sequence[list], repeats: int = 2, warmup: int = 20) -> dict:
    for ev in list(sessions)[:warmup]:
        model.score(ev)
    times, reported = [], []
    for _ in range(repeats):
        for ev in sessions:
            t = time.perf_counter()
            r = model.score(ev)
            times.append((time.perf_counter() - t) * 1000.0)
            reported.append(r.latency_ms)
    out = percentiles(times)
    out["reported_latency_ms"] = percentiles(reported)
    out["events_per_session_mean"] = float(sum(len(s) for s in sessions) / max(1, len(sessions)))
    return out


def bench_incremental(model, sessions: Sequence[list], warmup: int = 50) -> dict:
    times = []
    done = 0
    for ev in sessions:
        sc = model.session()
        for e in ev:
            t = time.perf_counter()
            sc.update(e)
            dt = (time.perf_counter() - t) * 1000.0
            done += 1
            if done > warmup:
                times.append(dt)
    return percentiles(times)


def main(argv: list[str] | None = None) -> None:
    import argparse
    from pathlib import Path

    from generator import load_sessions, load_split
    from kya.model import DATA_DIR, KYAModel, load_default

    ap = argparse.ArgumentParser(prog="python -m eval.bench")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--model", type=Path, help="override the cached default model")
    args = ap.parse_args(argv)
    model = KYAModel.load(args.model) if args.model else load_default()
    split = load_split(args.data / "split.json")
    sessions = [ev for meta, ev in load_sessions(args.data / "sessions.jsonl") if split[meta["session_id"]] == "test"]
    s = bench_score(model, sessions, repeats=1)
    i = bench_incremental(model, sessions[:100])
    print(f"machine: {machine()}")
    print(f"score(): {s['runs']} runs, p50 {s['p50_ms']:.2f} ms, p95 {s['p95_ms']:.2f} ms, p99 {s['p99_ms']:.2f} ms")
    print(f"incremental update: {i['runs']} runs, p50 {i['p50_ms']:.3f} ms, p95 {i['p95_ms']:.3f} ms, "
          f"p99 {i['p99_ms']:.3f} ms")


if __name__ == "__main__":
    main()

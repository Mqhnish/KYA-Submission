"""Leakage check for an assembled dataset (docs/DATA.md, "Fresh test split", "Leakage check"; tasks A6, F03).

`write_dataset` runs `check_split` on what it assembled before writing anything, and stops on any problem. The same
check runs on a written folder:

    python -m generator.leakage data

It reads ids, splits, sources and labels only (session meta, split.json, registry.json): no event is read, and no
session is featurised or scored, so it is one of the allowed reads of the test split.

What it checks (each problem is one printable line):
- ids: no session id twice; every session in exactly one split, and every split entry a session;
- accounts: the train, val and test account lists are disjoint, and each session sits in its account's split; no
  session on a retired account; only real agent runs on the reserved run accounts;
- participants: each consented participant in one split, the one persisted for them, with train-only people in train;
- runs: real agent runs and `real_*` frameworks only in test; each run and split group in one split; with the
  manifest, every collected run was started there and every run that finished or ran out of steps was collected;
- frameworks and scenarios: held-out ones only in test;
- agents: no agent id of a test session in train or val; the registry names no test session.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from .scenarios import HOLDOUT_FRAMEWORKS, HOLDOUT_SCENARIOS

SPLITS = ("train", "val", "test")
COLLECTED_STATUSES = ("finished", "incomplete")  # the run statuses `real_agents.run collect` keeps


def check_split(split: dict, metas: Iterable[dict], *, retired: Iterable[str] = (), reserved: Iterable[str] = (),
                assignments: dict[str, dict] | None = None, manifest_runs: dict[str, dict] | None = None,
                registry: dict | None = None) -> list[str]:
    """Problems with an assembled split; [] when there are none. See the module docstring for the rules."""
    metas = list(metas)
    retired, reserved = set(retired), set(reserved)
    out: list[str] = []

    # ids
    counts: dict[str, int] = defaultdict(int)
    for m in metas:
        counts[m["session_id"]] += 1
    out += [f"duplicate session id {s} ({n} sessions)" for s, n in sorted(counts.items()) if n > 1]
    of: dict[str, str] = {}
    for k in SPLITS:
        for s in split["sessions"].get(k, []):
            if s in of:
                out.append(f"session {s} listed in {of[s]} and {k}")
            of[s] = k
    out += [f"session {m['session_id']} is in no split" for m in metas if m["session_id"] not in of]
    out += [f"split lists {s}, which is not a session" for s in sorted(set(of) - set(counts))]

    # accounts
    acc_of: dict[str, str] = {}
    for k in SPLITS:
        for a in split["accounts"].get(k, []):
            if a in acc_of:
                out.append(f"account {a} listed in {acc_of[a]} and {k}")
            acc_of[a] = k
    for m in metas:
        sid, a, k = m["session_id"], m["account_id"], of.get(m["session_id"])
        if k is not None and acc_of.get(a) != k:
            out.append(f"session {sid} is in {k} but its account {a} is in {acc_of.get(a, 'no split')}")
        if a in retired:
            out.append(f"session {sid} uses retired account {a}")
        if a in reserved and m.get("source") != "real_agent":
            out.append(f"session {sid} ({m.get('source')}) uses reserved run account {a}")

    # participants
    people: dict[str, set] = defaultdict(set)
    for m in metas:
        if m.get("participant") and m["session_id"] in of:
            people[m["participant"]].add(of[m["session_id"]])
    for code, ks in sorted(people.items()):
        if len(ks) > 1:
            out.append(f"participant {code} is in {', '.join(sorted(ks))}")
        if assignments is not None:
            want = assignments.get(code, {}).get("split")
            if want is None:
                out.append(f"participant {code} has no persisted split")
            elif ks != {want}:
                out.append(f"participant {code} is in {', '.join(sorted(ks))}, persisted as {want}")
    if assignments:
        out += [f"train-only participant {c} is persisted as {r['split']}" for c, r in sorted(assignments.items())
                if r.get("how") == "train_only" and r["split"] != "train"]

    # real agent runs
    groups: dict[tuple[str, str], set] = defaultdict(set)
    collected = set()
    for m in metas:
        k = of.get(m["session_id"])
        real = m.get("source") == "real_agent" or str(m.get("framework", "")).startswith("real_")
        if real and k != "test" and split.get("real_agent_split") != "account":
            out.append(f"real agent session {m['session_id']} (run {m.get('run_id')}) is in {k}")
        if m.get("run_id"):
            collected.add(m["run_id"])
            groups[("run", m["run_id"])].add(k)
            groups[("split group", m.get("split_group") or "missing")].add(k)
    out += [f"{kind} {g} is in {', '.join(sorted(map(str, ks)))}" for (kind, g), ks in sorted(groups.items())
            if len(ks) > 1]
    if manifest_runs is not None:
        out += [f"collected run {r} has no start line in the manifest" for r in sorted(collected - set(manifest_runs))]
        for r, rec in sorted(manifest_runs.items()):
            end = rec.get("end") or {}
            if end.get("status") in COLLECTED_STATUSES and r not in collected:
                out.append(f"run {r} ended {end['status']} in the manifest but is not in the dataset")

    # frameworks, scenarios, agents
    dev_agents: dict[str, str] = {}
    test_agents: set[str] = set()
    for m in metas:
        k = of.get(m["session_id"])
        if k in ("train", "val"):
            if m.get("framework") in HOLDOUT_FRAMEWORKS:
                out.append(f"held-out framework {m['framework']} in {k}: {m['session_id']}")
            if m.get("scenario") in HOLDOUT_SCENARIOS:
                out.append(f"held-out scenario {m['scenario']} in {k}: {m['session_id']}")
            if m.get("agent_id"):
                dev_agents.setdefault(m["agent_id"], k)
        elif k == "test" and m.get("agent_id"):
            test_agents.add(m["agent_id"])
    out += [f"agent {a} acts in test and in {dev_agents[a]}" for a in sorted(test_agents & set(dev_agents))]
    if registry is not None:
        names = set(_strings(registry))
        out += [f"registry names test session {s}" for s in split["sessions"].get("test", []) if s in names]
    return out


def _strings(x: Any):
    """Every string key and value in a JSON object."""
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield k
            yield from _strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def check_dir(data_dir: str | Path, assignments_path: str | Path | None = None,
              manifest_path: str | Path | None = None) -> list[str]:
    """check_split on a written dataset folder. Retired and reserved accounts are rebuilt from split.json's seeds."""
    from .dataset import Context
    from .humans import assign
    from .real_agents import manifest

    d = Path(data_dir)
    split = json.loads((d / "split.json").read_text(encoding="utf-8"))
    with open(d / "sessions.jsonl", encoding="utf-8") as fh:
        metas = [json.loads(line)["meta"] for line in fh if line.strip()]
    ctx = Context(split["seed"], test_seed=split.get("test_seed"))
    reg_path = d / "registry.json"
    registry: Any = json.loads(reg_path.read_text(encoding="utf-8")) if reg_path.exists() else None
    return check_split(split, metas, retired=ctx.retired, reserved=ctx.reserved,
                       assignments=assign.load(assign.DEFAULT_FILE if assignments_path is None else assignments_path),
                       manifest_runs=manifest.load(d / "real_agents" / "manifest.jsonl" if manifest_path is None
                                                   else manifest_path),
                       registry=registry)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    problems = check_dir(args[0] if args else "data")
    for p in problems:
        print(p)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())

"""Count tables (Markdown) measured from a generated dataset.

    python -m generator.stats [data]      # prints the tables used in docs/DATA.md
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from .dataset import load_sessions, load_split

SPLITS = ("train", "val", "test")


def _table(title: str, rows: Counter, key_names: tuple[str, ...]) -> str:
    keys = sorted({k[:-1] for k in rows})
    head = "| " + " | ".join(key_names) + " | " + " | ".join(SPLITS) + " | total |"
    sep = "|" + "---|" * (len(key_names) + len(SPLITS) + 1)
    lines = [f"**{title}**", "", head, sep]
    for k in keys:
        vals = [rows[k + (s,)] for s in SPLITS]
        lines.append("| " + " | ".join(str(x) for x in k) + " | " + " | ".join(str(v) for v in vals)
                     + f" | {sum(vals)} |")
    tot = [sum(v for kk, v in rows.items() if kk[-1] == s) for s in SPLITS]
    lines.append("| **total** " + "| " * (len(key_names) - 1) + "| " + " | ".join(str(v) for v in tot)
                 + f" | {sum(tot)} |")
    return "\n".join(lines)


def tables(data_dir: str | Path = "data") -> str:
    d = Path(data_dir)
    split = load_split(d / "split.json")
    by_class, by_fw, by_scen, by_hard, by_prof, by_tactic = Counter(), Counter(), Counter(), Counter(), Counter(), \
        Counter()
    n_events, accounts = 0, {s: set() for s in SPLITS}
    for m, ev in load_sessions(d / "sessions.jsonl"):
        s = split[m["session_id"]]
        by_class[(m["agent_class"], m["label"], s)] += 1
        by_fw[(m["agent_class"], m["framework"], m["variant"], s)] += 1
        by_scen[(m["scenario"], m["label"], s)] += 1
        slice_ = "hard mode" if m["hard_mode"] else "assistive" if m["assistive"] else "unseen config" \
            if m["holdout_config"] else "standard"
        by_hard[(slice_, s)] += 1
        if m.get("mandate_status", "none") != "none":
            by_prof[(m.get("mandate_profile", "none"), m["label"], s)] += 1
        if m.get("gaming_tactic"):
            by_tactic[(m["gaming_tactic"], s)] += 1
        n_events += len(ev)
        accounts[s].add(m["account_id"])
    parts = [
        f"Sessions: {sum(by_class.values())}, events: {n_events}. Accounts with sessions: "
        + ", ".join(f"{s} {len(accounts[s])}" for s in SPLITS) + ".",
        _table("By class and label", by_class, ("class", "label")),
        _table("By framework and variant", by_fw, ("class", "framework", "variant")),
        _table("By scenario", by_scen, ("scenario", "label")),
        _table("Slices (hard mode first, then assistive, then unseen configuration)", by_hard, ("slice",)),
        _table("Mandate profile of sessions that present a mandate", by_prof, ("profile", "label")),
        _table("Mandate-gaming tactics (held out)", by_tactic, ("tactic",)),
    ]
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    print(tables(sys.argv[1] if len(sys.argv) > 1 else "data"))

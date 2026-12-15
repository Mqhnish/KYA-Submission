"""M4 (G3): do the mandate-use features fire on mandate gaming? Descriptive, train and val only.

    python -m eval.dev_gaming_features      # make devgaming; writes eval/dev_gaming_features.json

For each split it compares, at the decision point, sessions of each `gaming_tactic` with legitimate sessions that
carry a mandate: the 10th, 50th and 90th percentile of each mandate-use feature (values of -1, "not applicable", are
left out), and how often the two signals of the G3 policy floor fire (cap utilisation at least 0.95, a first payment
to an allow-listed payee, either one under a valid mandate). Nothing is trained or tuned. Test sessions are skipped
before any feature is computed (`eval.dev_select.build_dev_dataset`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from kya.features import feature_names
from kya.model import DATA_DIR

FEATURES = ("mandate_cap_utilisation", "mandate_near_cap_share", "mandate_window_velocity",
            "mandate_expiry_left_frac", "mandate_first_payee_txns")
TACTICS = ("cap_probe", "allowlisted_first_payee", "expiry_burst", "salami")
CAP_SIGNAL = 0.95  # the G3 pre-registration's threshold, not tuned here
LEGIT = "legitimate with a mandate"


def _quantiles(v: np.ndarray) -> list[float] | None:
    v = v[v != -1]
    return None if not len(v) else [round(float(q), 3) for q in np.quantile(v, (0.1, 0.5, 0.9))]


def gaming_feature_table(X: np.ndarray, metas: list[dict], split_of: dict[str, str],
                         splits: tuple[str, ...] = ("train", "val")) -> dict:
    """{split: {group: {n, features: {name: [p10, p50, p90] | None}, signals: {...}}}}."""
    names = feature_names()
    col = {f: X[:, names.index(f)] for f in FEATURES + ("mandate_present", "mandate_valid")}
    sp = np.array([split_of[m["session_id"]] for m in metas])
    if "test" in set(sp) and "test" in splits:
        raise ValueError("this table is for development splits only")
    legit = np.array([m["label"] == "legitimate" for m in metas]) & (col["mandate_present"] == 1)
    tactic = np.array([m.get("gaming_tactic") if m.get("scenario") == "mandate_gaming" else None for m in metas],
                      dtype=object)
    cap = (col["mandate_valid"] == 1) & (col["mandate_cap_utilisation"] >= CAP_SIGNAL)
    first = (col["mandate_valid"] == 1) & (col["mandate_first_payee_txns"] > 0)
    out: dict = {}
    for s in splits:
        groups = {LEGIT: legit & (sp == s)}
        groups.update({t: (tactic == t) & (sp == s) for t in TACTICS})
        out[s] = {}
        for g, k in groups.items():
            n = int(k.sum())
            out[s][g] = {
                "n": n,
                "features": {f: _quantiles(col[f][k]) for f in FEATURES},
                "signals": {"cap_utilisation_ge_0.95": int((cap & k).sum()),
                            "first_payee_under_mandate": int((first & k).sum()),
                            "either (G3 floor fires)": int(((cap | first) & k).sum())},
            }
    return out


def render(table: dict, split: str = "val") -> str:
    rows = table[split]
    head = "| group | n | " + " | ".join(f"`{f}`" for f in FEATURES) + " | G3 floor fires |"
    lines = [head, "|" + "---|" * (len(FEATURES) + 3)]
    for g, r in rows.items():
        cells = ["n/a" if q is None else f"{q[1]:.2f} ({q[0]:.2f}-{q[2]:.2f})" for q in r["features"].values()]
        lines.append(f"| {g} | {r['n']} | " + " | ".join(cells) + f" | {r['signals']['either (G3 floor fires)']} |")
    return "\n".join(lines)


def run(data_dir=DATA_DIR, out_json: Path | str = Path("eval/dev_gaming_features.json"), log=print) -> dict:
    from eval.dev_select import build_dev_dataset
    from kya.model import data_fingerprint

    X, metas, split_of, _, _ = build_dev_dataset(data_dir)
    table = gaming_feature_table(X, metas, split_of)
    result = {"data_fingerprint": data_fingerprint(data_dir), "splits": ["train", "val"],
              "note": "descriptive; median (10th-90th percentile); -1 values left out", "table": table}
    Path(out_json).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for s in ("train", "val"):
        log(f"\n{s}\n" + render(table, s))
    log(f"\nWrote {out_json}; train and val only, no test features.")
    return result


if __name__ == "__main__":
    run()

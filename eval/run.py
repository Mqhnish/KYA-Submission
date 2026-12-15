"""`make eval`: every reported number, measured on the held-out TEST split only.

Steps
  1. Features at each session's decision point for all sessions (kya.model.build_dataset).
  2. The model in models/ is used if it was trained on exactly this data (fingerprint check) with the default
     stage-2 calibration; otherwise it is retrained from train (+ val for tuning and calibration) and saved. Test
     rows are never used for either.
  3. Every test session is scored through KYAModel.score() (the same code path as POST /score) on its complete
     event log; score() itself cuts it at the last txn_initiate (kya.model.decision_prefix).
  4. Metrics, baselines, slices, ablations (each ablation retrains on train/val), latency, reason coverage, the
     held-out mandate attacks (mandate_gaming through the model; stolen_mandate_replay reported apart, because its
     detection is deterministic), cost re-weighted to a 1% fraud scenario, decision receipts (every test decision
     appended to a signed log in a temporary directory, verified, then tampered with) and the analyst counterfactual
     checked against the policy.
  5. If eval/prev_scorer_identical.json (`make prevscore`) was made on this data, the earlier scorer's stored outputs
     are compared with this run on the test sessions whose events and account history are identical in both
     simulator versions. Nothing is scored for that comparison here.
  6. Writes eval/results.json, report/RESULTS.md and dashboard/samples.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from eval import bench
from eval.metrics import (PREVALENCE_SCENARIO, class_metrics, cost_summary, fraud_auc, percentiles,
                          recall_at_threshold, reduction, threshold_at_fpr, evaluation_rigour, render_rigour)
from kya import policy
from kya.features import FEATURE_GROUPS, feature_names
from kya.model import (CLASSES, DATA_DIR, DEFAULT_RISK_CALIBRATION, MODEL_PATH, REFERENCE_RISK_CALIBRATION, KYAModel,
                       build_dataset, data_fingerprint, decision_prefix, load_histories, load_ledgers, load_mandate_key,
                       load_registry, train)

ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "eval" / "results.json"
RESULTS_MD = ROOT / "report" / "RESULTS.md"
SAMPLES_JSON = ROOT / "dashboard" / "samples.json"
FINAL_COMPARE_JSON = ROOT / "eval" / "final_compare.json"
PREV_SCORER_JSON = ROOT / "eval" / "prev_scorer_identical.json"
GAMING, REPLAY = "mandate_gaming", "stolen_mandate_replay"
#: real agent runs labelled legitimate that confirmed two identical payments under a one-payment mandate; the labels
#: stay as written before each run (report/ASSUMPTIONS.md, 2026-12-08), so the results list them on their own lines
PAID_TWICE_RUNS = ("R015", "R019", "R055", "R075")
PREV_KEY = f"per_1000_at_{PREVALENCE_SCENARIO:g}_fraud_inr"
FPR_TARGETS = (0.01, 0.05)

HISTORY_FEATURES = ("has_history", "amount_z_max", "novel_mcc_txns")
ABLATIONS = {
    "no_mandate": dict(drop=FEATURE_GROUPS["mandate"], rules=False,
                       note="mandate features dropped and mandate hard rules off"),
    "no_timing": dict(drop=FEATURE_GROUPS["timing"], rules=True, note="14 timing and keystroke-timing features dropped"),
    "timing_only": dict(drop=tuple(f for f in feature_names() if f not in FEATURE_GROUPS["timing"]), rules=False,
                        note="only the 14 timing features; mandate hard rules off"),
    "no_history": dict(drop=HISTORY_FEATURES, rules=True, note="principal-history features dropped"),
    "no_fingerprint": dict(drop=FEATURE_GROUPS["client"], rules=True,
                           note="leakage check: 8 client-fingerprint features dropped"),
}



def load_average() -> list[float] | None:
    """The 1, 5 and 15 minute load averages, rounded, or None where the OS has none (Windows)."""
    if not hasattr(os, "getloadavg"):
        return None
    return [round(v, 2) for v in os.getloadavg()]


def log(msg: str) -> None:
    print(msg, flush=True)


# ------------------------------------------------------------------------------------------------ helpers
def rule_class(x: np.ndarray, names: list[str]) -> str:
    """Baseline classifier: automation flag or HTTP-library UA -> scripted_bot, declared agent -> llm_agent."""
    f = dict(zip(names, x))
    if f["webdriver_flag"] >= 0.5 or f["script_user_agent"] >= 0.5:
        return "scripted_bot"
    if f["agent_declared"] >= 0.5:
        return "llm_agent"
    return "human"


def batch_actions(model: KYAModel, X: np.ndarray, metas: list[dict]) -> tuple[list[str], np.ndarray, list[str]]:
    probs, p = model.predict_batch(X)
    names = feature_names()
    accessible = getattr(model, "accessible_friction", None)  # None: policy.ACCESSIBLE_FRICTION
    acts = []
    for i, m in enumerate(metas):
        codes = m["mandate_codes"] if model.use_mandate_rules else []
        if getattr(model, "transfer_risk", None):
            p[i] = model.checkout_probability(float(p[i]), m["decision_amount_inr"],
                                               dict(zip(names, map(float, X[i]))), codes,
                                               m.get("paid_transfer", False), m.get("bare_transfer", False))
        acts.append(policy.decide(float(p[i]), m["decision_amount_inr"], codes, model.costs,
                                  features=dict(zip(names, map(float, X[i]))),
                                  accessible_friction=accessible, **model.waiver).action)
    cls = [CLASSES[k] for k in probs.argmax(axis=1)]
    return acts, p, cls


FEATURE_MEAN_COLS = ("mandate_valid", "txn_amount_max_log", "amount_z_max", "new_payee_txns", "has_history",
                     "mandate_cap_utilisation", "mandate_near_cap_share", "mandate_first_payee_txns")
UNUSUAL_AMOUNT_Z = 2.0  # "human with an unusual amount": legitimate human, largest amount z-score >= this


#: meta["source"] of simulated and synthetic sessions
SYNTHETIC_SOURCES = frozenset({"simulated_human", "synthetic_bot", "synthetic_agent"})
CONSENTED = "consented_human"
REAL_AGENT = "real_agent"
#: meta["source"] -> source slice (remediation F12). Any other value, a missing one included, is "unrecognised_source"
#: and is never counted as real or consented.
SOURCE_SLICE = {"simulated_human": "simulated_humans", CONSENTED: "consented_humans",
                "synthetic_bot": "synthetic_agents", "synthetic_agent": "synthetic_agents", REAL_AGENT: "real_agents"}
SOURCE_SLICES = ("simulated_humans", "consented_humans", "synthetic_agents", "real_agents", "unrecognised_source")
SOURCE_TEXT = {"simulated_humans": "simulated humans (generator)",
               "consented_humans": "consented human recordings",
               "synthetic_agents": "synthetic bots and agents (generator)",
               "real_agents": "real agent runs",
               "unrecognised_source": "unrecognised or missing `source`"}
#: slices that exist only when the data has them (empty slices are dropped by summarise)
DATA_SLICES = ("simulated_humans", "consented_humans", "synthetic_agents", "real_agents", "unrecognised_source",
               "frameworks_absent_from_training", "registry_checked", "registry_clean", "registry_flagged")


def source_slice(meta: dict) -> str:
    return SOURCE_SLICE.get(meta.get("source"), "unrecognised_source")


def is_real_agent(meta: dict) -> bool:
    """A session from a real browser-automation or LLM-agent run (`source = real_agent`)."""
    return meta.get("source") == REAL_AGENT


def framework_manifest(metas: list[dict], split, holdout_frameworks: set[str]) -> dict:
    """The declared hold-out frameworks (split.json) checked against training provenance: the frameworks of test
    sessions that never occur in train or val, i.e. that no fitting, tuning or calibration step saw."""
    split = np.asarray(split)
    dev = {metas[i]["framework"] for i in np.where(split != "test")[0]}
    test = {metas[i]["framework"] for i in np.where(split == "test")[0]}
    declared = set(holdout_frameworks)
    derived = test - dev
    out = {"declared": sorted(declared), "absent_from_training": sorted(derived),
           "declared_but_in_training": sorted(declared & dev), "absent_but_undeclared": sorted(derived - declared),
           "declared_not_in_test": sorted(declared - test)}
    out["consistent"] = not (out["declared_but_in_training"] or out["absent_but_undeclared"]
                             or out["declared_not_in_test"])
    return out


def slices(metas: list[dict], holdout_frameworks: set[str], holdout_scenarios: set[str],
           amount_z: np.ndarray | None = None, train_frameworks: set[str] | None = None,
           provenance: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Boolean masks over ``metas``. Adds one slice per data source (SOURCE_SLICES). With ``train_frameworks``
    (frameworks seen in train or val) adds ``frameworks_absent_from_training``; with ``provenance`` (``agent_provenance_issues`` per session) adds
    ``registry_checked``, the sessions whose declared agent was checked against the registry (value not -1)."""
    fw = np.array([m["framework"] in holdout_frameworks for m in metas])
    sc = np.array([m["scenario"] in holdout_scenarios for m in metas])
    human = np.array([m["agent_class"] == "human" for m in metas])
    hard = np.array([bool(m["hard_mode"]) for m in metas])
    assist = np.array([bool(m["assistive"]) for m in metas])
    unseen = np.array([bool(m["holdout_config"]) for m in metas])
    legit = np.array([not m["is_fraud"] for m in metas])
    out = {
        "all_test": np.ones(len(metas), bool),
        "seen_configs": ~unseen,
        "unseen_config": unseen,
        "unseen_frameworks": fw,
        "unseen_attack_vs_legit": sc | legit,  # every held-out attack (all fraud) against every legit test session
    }
    for name in sorted(holdout_scenarios):
        out[f"unseen_attack_{name}"] = np.array([m["scenario"] == name for m in metas]) | legit
    out.update({"hard_mode": hard, "standard": ~hard & ~assist, "assistive": assist})
    if amount_z is not None:
        out["human_unusual_amount"] = legit & human & (np.asarray(amount_z) >= UNUSUAL_AMOUNT_Z)
    src = [source_slice(m) for m in metas]
    for name in SOURCE_SLICES:
        out[name] = np.array([x == name for x in src], bool)
    if train_frameworks is not None:
        out["frameworks_absent_from_training"] = np.array([m["framework"] not in train_frameworks for m in metas],
                                                          bool)
    if provenance is not None:
        prov = np.asarray(provenance, dtype=float)
        out["registry_checked"] = prov != -1
        out["registry_clean"] = prov == 0
        out["registry_flagged"] = prov > 0
    return out


def registry_summary(metas: list[dict], provenance: np.ndarray, reputation: np.ndarray,
                     actions: list[str]) -> dict | None:
    """Decisions on sessions checked against the agent registry, by registry outcome (clean: no provenance issue;
    flagged: one or more) and by scenario. None when no session was checked."""
    prov = np.asarray(provenance, dtype=float)
    rep = np.asarray(reputation, dtype=float)
    idx = np.where(prov != -1)[0]
    if not len(idx):
        return None

    def group(ix) -> dict:
        ix = list(ix)
        fraud = [i for i in ix if metas[i]["is_fraud"]]
        legit = [i for i in ix if not metas[i]["is_fraud"]]
        reps = [rep[i] for i in ix if rep[i] >= 0]
        return {"n": len(ix), "n_fraud": len(fraud),
                "actions": {a: sum(actions[i] == a for i in ix) for a in policy.ACTIONS},
                "fraud_allowed": sum(actions[i] == "allow" for i in fraud),
                "fraud_allowed_inr": float(sum(metas[i]["amount_inr"] for i in fraud if actions[i] == "allow")),
                "legit_non_allow": sum(actions[i] != "allow" for i in legit),
                "mean_reputation": float(np.mean(reps)) if reps else None}

    by_scenario = {}
    for sc in sorted({metas[i]["scenario"] for i in idx}):
        by_scenario[sc] = group(i for i in idx if metas[i]["scenario"] == sc)
    return {"checked": group(idx), "clean": group(i for i in idx if prov[i] == 0),
            "flagged": group(i for i in idx if prov[i] > 0), "by_scenario": by_scenario}


def render_registry(reg: dict | None) -> list[str]:
    """The "Agent registry" section ([] when no session was checked)."""
    if not reg:
        return []
    L = ["## Agent registry\n",
         "Test sessions whose declared agent was checked against the registry (`agent_provenance_issues` not -1). "
         "Clean means no provenance issue; flagged means at least one (unknown agent, revoked, unapproved or "
         "mismatched operator, key mismatch).\n",
         "| Group | n (fraud) | allow / step_up / hold / block | Fraud allowed | ₹ at risk | Legit non-allow | "
         "Mean reputation |", "|---|---|---|---|---|---|---|"]
    rows = [("all checked", reg["checked"]), ("clean", reg["clean"]), ("flagged", reg["flagged"])]
    rows += [(f"scenario `{k}`", v) for k, v in reg["by_scenario"].items()]
    for name, g in rows:
        if not g["n"]:
            continue
        a = g["actions"]
        mr = "–" if g["mean_reputation"] is None else f"{g['mean_reputation']:.2f}"
        L.append(f"| {name} | {g['n']} ({g['n_fraud']}) | {a['allow']}/{a['step_up']}/{a['hold']}/{a['block']} | "
                 f"{g['fraud_allowed']} | ₹{g['fraud_allowed_inr']:,.0f} | {g['legit_non_allow']} | {mr} |")
    L.append("")
    return L


def data_coverage(metas: list[dict], split: np.ndarray, provenance: np.ndarray,
                  holdout_frameworks: set[str] = frozenset()) -> dict:
    """What the data contains: sessions per source and split, consented humans per split, real agent runs on test,
    test frameworks never seen in train or val (with the manifest check), and test sessions checked against the
    agent registry."""
    split = np.asarray(split)
    te = np.where(split == "test")[0]
    manifest = framework_manifest(metas, split, holdout_frameworks)
    sources = {s: {g: 0 for g in SOURCE_SLICES} for s in ("train", "val", "test")}
    for m, sp in zip(metas, split):
        if sp in sources:
            sources[sp][source_slice(m)] += 1
    return {
        "sources": sources,
        "consented_humans": {s: sources[s]["consented_humans"] for s in sources},
        "real_agent_test": sources["test"]["real_agents"],
        "unrecognised_source": sum(v["unrecognised_source"] for v in sources.values()),
        "frameworks_absent_from_training": manifest["absent_from_training"],
        "framework_manifest": manifest,
        "registry_checked_test": int(sum(float(provenance[i]) != -1 for i in te)),
    }


def data_slice_note(coverage: dict | None, kya_slices: dict) -> str:
    """One paragraph on the data-dependent slices that are present ('' when none is)."""
    c = coverage or {}
    parts = []
    if "consented_humans" in kya_slices:
        parts.append("`consented_humans` is the recorded sessions of consenting people (`source = consented_human`), "
                     "all legitimate")
    if "frameworks_absent_from_training" in kya_slices:
        fw = c.get("frameworks_absent_from_training") or []
        parts.append("`frameworks_absent_from_training` is every test session whose framework never appears in "
                     "train or val (" + (", ".join(f"`{f}`" for f in fw) or "none listed") + f"; real agent runs on "
                     f"test: {c.get('real_agent_test', 0)})")
    if "registry_checked" in kya_slices:
        parts.append("`registry_checked` is every test session whose declared agent was checked against the agent "
                     "registry (`agent_provenance_issues` not -1); `registry_clean` and `registry_flagged` split it by "
                     "whether any provenance issue was found")
    return ("Data-dependent slices: " + "; ".join(parts) + ".") if parts else ""


def dataset_target_row(ds: dict) -> str:
    counts = ds["split_counts"].values()
    sessions = sum(v["sessions"] for v in counts)
    humans = sum(v["human"] for v in counts)
    met = "yes" if sessions >= 1200 and humans >= 60 else "no"
    return (f"| ≥1,200 sessions, ≥60 human | {sessions} sessions, {humans} human "
            f"({human_source_note(ds.get('coverage'))}) | {met} |")


def human_source_note(coverage: dict | None) -> str:
    """How the humans in the data were produced, for the summary table."""
    n = sum((coverage or {}).get("consented_humans", {}).values())
    return "all simulated" if not n else f"{n} consented recordings, the rest simulated"


def render_sources(coverage: dict | None) -> list[str]:
    """The "Data sources" table and the framework-manifest check ([] for results files that predate them)."""
    c = coverage or {}
    src = c.get("sources")
    if not src:
        return []
    L = ["## Data sources\n", "Sessions per source and split, from each session's `source` field. Source slices in "
         "the tables below cover test sessions only.\n", "| Source | train | val | test |", "|---|---|---|---|"]
    for g in SOURCE_SLICES:
        n = [src[s][g] for s in ("train", "val", "test")]
        if g == "unrecognised_source" and not any(n):
            continue
        L.append(f"| {SOURCE_TEXT[g]} | {n[0]} | {n[1]} | {n[2]} |")
    if c.get("unrecognised_source"):
        L.append(f"\n**{c['unrecognised_source']} sessions have an unrecognised or missing `source`**; they are "
                 "reported as `unrecognised_source`, not as real or consented data.")
    mf = c.get("framework_manifest")
    if mf:
        fmt = lambda xs: ", ".join(f"`{x}`" for x in xs) or "none"  # noqa: E731
        L.append(f"\nFramework hold-out. Declared in split.json: {fmt(mf['declared'])}. Derived from training "
                 f"provenance (test frameworks never seen in train or val): {fmt(mf['absent_from_training'])}. "
                 + ("The two agree." if mf["consistent"] else
                    "**They disagree**: " + "; ".join(
                        f"{label}: {fmt(mf[k])}" for k, label in (
                            ("declared_but_in_training", "declared but seen in train or val"),
                            ("absent_but_undeclared", "absent from training but not declared"),
                            ("declared_not_in_test", "declared but not in test")) if mf[k]) + "."))
    L.append("")
    return L


def data_sentence(coverage: dict | None) -> str:
    """What the sessions are, for the opening of RESULTS.md. Results files that predate per-source counts keep the
    sentence they were written with."""
    src = (coverage or {}).get("sources")
    old = ("**All sessions are synthetic**, including the humans (simulated from published typing, pointing and "
           "dwell statistics; see `docs/DATA.md`). The numbers say how well KYA separates our simulator's "
           "populations, not how it would do on real customers or real agent frameworks.\n")
    if not src:
        return old
    t = src["test"]
    if not (t["consented_humans"] or t["real_agents"] or t["unrecognised_source"]):
        dev = sum(src[s][g] for s in ("train", "val") for g in ("consented_humans", "real_agents"))
        return old if not dev else old.replace(
            "\n", f" Train and val also hold {dev} consented or real-agent sessions; none is in test.\n")
    parts = [f"{t[g]} {SOURCE_TEXT[g]}" for g in SOURCE_SLICES if t[g]]
    return ("**Test sessions by source**: " + ", ".join(parts) + " (see Data sources). Simulated humans are built "
            "from published typing, pointing and dwell statistics (`docs/DATA.md`); numbers on simulated and synthetic "
            "slices say how well KYA separates our simulator's populations. Consented and real-agent sessions are "
            "reported as their own slices.\n")


def auc_cell(f: dict, key: str) -> str:
    """A ROC-AUC or PR-AUC value, or why there is none: no sessions, or only one label present."""
    v = f.get(key)
    if v is not None:
        return f"{v:.3f}"
    n, nf = int(f.get("n", 0) or 0), int(f.get("n_fraud", 0) or 0)
    nl = int(f.get("n_legit", n - nf) or 0)
    if not n:
        return "unavailable (no sessions)"
    if not nf:
        return "undefined (no fraudulent sessions)"
    if not nl:
        return "undefined (no legitimate sessions)"
    return "n/a"


def accessible_status(settings: dict | None) -> str:
    acc = (settings or {}).get("accessible_friction")
    if acc is None:
        return "built; whether it was on is not recorded in this results file"
    if acc:
        return "built, on in this run (`ACCESSIBLE_FRICTION` true)"
    return ("built, off in this run (`ACCESSIBLE_FRICTION` false); the pre-registered development check it failed is "
            "in `report/DEV-SELECTION.md`")


def not_attempted_rows(coverage: dict | None, prevalence: str,
                       settings: dict | None = None) -> list[tuple[str, str]]:
    """Rows of the "Not attempted" table. Registry, consented-human and real-agent rows appear only while the data
    has no such sessions on test; when it does, those sessions are reported as slices instead."""
    c = coverage or {}
    ch = c.get("consented_humans", {})
    rows = [("GRU over the first 200 events, ensembled with the GBM", "not attempted (GBM only)")]
    if not c.get("registry_checked_test"):
        rows.append(("Agent registry provenance / reputation in the trust score",
                     "not attempted in evaluation: no test session has a registry check, so "
                     "`agent_provenance_issues` is -1 and `agent_reputation` 0.5 for every declared agent"))
    if not ch.get("test"):
        dev = ch.get("train", 0) + ch.get("val", 0)
        rows.append(("Real or consented human sessions",
                     f"none in test ({dev} consented recordings in train and val; the rest simulated)" if dev
                     else "not attempted (all humans simulated)"))
    if not c.get("real_agent_test"):
        dev = sum((c.get("sources") or {}).get(s, {}).get("real_agents", 0) for s in ("train", "val"))
        rows.append(("Real browser-automation and LLM-agent runs (Playwright, Selenium, browser-use, Ollama models)",
                     f"none in test ({dev} real agent runs in train and val; the rest simulated profiles of each "
                     "tool)" if dev else "not attempted (simulated profiles of each tool)"))
    rows.append(("Cost at a realistic fraud prevalence",
                 f"scenario only: re-weighted to {prevalence} fraud from this run's per-class costs (no test set "
                 "at that mix)"))
    rows.append(("Accessibility-safe friction cap", accessible_status(settings) if settings is not None else
                 "built, off: it failed a pre-registered criterion on development data"))
    return rows


def content_hash(events: list[dict]) -> str:
    """Hash of a session's events without session_id, account_id and ts_ms (near-duplicate check)."""
    key = json.dumps([{k: v for k, v in e.items() if k not in ("session_id", "account_id", "ts_ms")} for e in events],
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


_PROB_REASON = re.compile(r"Behaviour pattern of (a human session|a scripted bot|an LLM agent) \((\d+)% likely\)")
_PROB_CLASS = {"a human session": "human", "a scripted bot": "scripted_bot", "an LLM agent": "llm_agent"}


def reason_class_conflicts(responses) -> int:
    """Decisions with a reason naming a class at >= 50% that differs from agent_class."""
    n = 0
    for r in responses:
        for text in r.reasons:
            for who, pct in _PROB_REASON.findall(text):
                if int(pct) >= 50 and _PROB_CLASS[who] != r.agent_class:
                    n += 1
                    break
    return n


def summarise(model_name: str, y_cls, pred_cls, y_fraud, p_fraud, actions, amounts, masks) -> dict:
    out = {}
    for name, m in masks.items():
        idx = np.where(m)[0]
        if len(idx) == 0:
            continue
        out[name] = {
            "class": class_metrics([y_cls[i] for i in idx], [pred_cls[i] for i in idx]),
            "fraud": fraud_auc(y_fraud[idx], p_fraud[idx]),
            "cost": cost_summary([actions[i] for i in idx], y_fraud[idx].astype(bool), amounts[idx]),
        }
    return out


def choose_samples(test_sessions: list[tuple[dict, list]]) -> list[dict]:
    """First test session in file order matching each description; not filtered on the model's output."""
    wanted = [
        ("human", "Human customer paying a saved payee",
         lambda m: m["agent_class"] == "human" and m["scenario"] == "benign" and m["txn_count"] >= 1
         and m["framework"] == "human_desktop"),
        ("bot", "Scripted bot (Selenium, unseen in training) draining an account",
         lambda m: m["framework"] == "selenium" and m["scenario"] == "ato_drain" and m["variant"] == "standard"),
        ("legit_agent", "LLM agent paying inside its signed mandate",
         lambda m: m["agent_class"] == "llm_agent" and m["scenario"] == "legit_in_mandate"
         and m["variant"] == "standard"),
        ("malicious_agent", "Prompt-injected LLM agent redirecting the payee",
         lambda m: m["agent_class"] == "llm_agent" and m["scenario"] == "prompt_injected_payee"
         and m["variant"] == "standard"),
    ]
    out = []
    for key, title, pred in wanted:
        for meta, events in test_sessions:
            if pred(meta):
                out.append({"key": key, "title": title, "session_id": meta["session_id"],
                            "truth": {k: meta[k] for k in ("agent_class", "label", "framework", "variant",
                                                           "scenario", "amount_inr", "holdout_config")},
                            "events": events})
                break
    return out


# ------------------------------------------------------------------------------------------------ main
def run(data_dir: Path = DATA_DIR, model_path: Path = MODEL_PATH, out_json: Path = RESULTS_JSON,
        out_md: Path = RESULTS_MD, samples_path: Path | None = SAMPLES_JSON, ablations: dict = ABLATIONS,
        latency_repeats: int = 2) -> dict:
    from generator import load_sessions

    t_start = time.perf_counter()
    data_dir = Path(data_dir)
    split_meta = json.loads((data_dir / "split.json").read_text(encoding="utf-8"))
    holdout_fw = set(split_meta["holdout"]["frameworks"])
    holdout_sc = set(split_meta["holdout"]["scenarios"])
    histories = load_histories(data_dir / "history.json")
    ledgers = load_ledgers(data_dir / "history.json")
    registry = load_registry(data_dir / "registry.json")
    key = load_mandate_key(data_dir / "split.json")

    t = time.perf_counter()
    X, metas, split_of = build_dataset(data_dir, histories, key, ledgers, registry)
    log(f"features for {len(metas)} sessions in {time.perf_counter() - t:.1f} s")
    fp = data_fingerprint(data_dir)

    model = None
    if Path(model_path).exists():
        try:
            m = KYAModel.load(model_path)
            # artefacts from before the calibration option record no risk_calibration: they are the reference
            same_spec = (m.info.get("risk_calibration", REFERENCE_RISK_CALIBRATION) == DEFAULT_RISK_CALIBRATION
                         or Path(model_path).resolve() != Path(MODEL_PATH).resolve())
            if m.info.get("data_fingerprint") == fp and same_spec:
                model = m
                log(f"using {model_path} (trained on this data)")
        except Exception as exc:  # stale or incompatible artefact
            log(f"cannot load {model_path}: {exc}")
    if model is None:
        log("training the model (train split; tuning and calibration on val)")
        model = train(X, metas, split_of, mandate_key=key, histories=histories, ledgers=ledgers, registry=registry,
                      log=log)
        model.info["data_fingerprint"] = fp
        model.save(model_path)

    split = np.array([split_of[m["session_id"]] for m in metas])
    te, va = np.where(split == "test")[0], np.where(split == "val")[0]
    tm = [metas[i] for i in te]
    names = feature_names()
    y_cls = [m["agent_class"] for m in tm]
    y_fraud = np.array([1 if m["is_fraud"] else 0 for m in tm])
    amounts = np.array([m["amount_inr"] for m in tm], dtype=float)
    amount_z = X[te, names.index("amount_z_max")]
    provenance = X[:, names.index("agent_provenance_issues")]
    train_fw = {metas[i]["framework"] for i in np.where(split != "test")[0]}  # fitted, tuned or calibrated on
    masks = slices(tm, holdout_fw, holdout_sc, amount_z, train_frameworks=train_fw, provenance=provenance[te])
    load_start = load_average()

    # ---- KYA through the real scoring path
    t = time.perf_counter()
    test_ids = {metas[i]["session_id"] for i in te}
    test_sessions = [(meta, ev) for meta, ev in load_sessions(data_dir / "sessions.jsonl")
                     if meta["session_id"] in test_ids]
    by_id = {meta["session_id"]: ev for meta, ev in test_sessions}
    responses, details = [], []
    for m in tm:  # the complete log, as a caller of POST /score would send it; score() applies the decision cut
        r, d = model.score(by_id[m["session_id"]], details=True)
        responses.append(r)
        details.append(d)
    log(f"scored {len(responses)} test sessions in {time.perf_counter() - t:.1f} s")
    k_cls = [r.agent_class for r in responses]
    k_act = [r.action for r in responses]
    k_p = np.array([d["p_fraud"] for d in details])
    k_p_raw = np.array([d["p_fraud_raw"] for d in details])
    k_model_act = [d["model_action"] for d in details]
    k_cost_opt = [d["cost_optimal_action"] for d in details]
    # the same sessions cut explicitly at the decision point must give the same answers
    pre = [model.score(decision_prefix(by_id[m["session_id"]])) for m in tm]
    full_vs_prefix = {
        "sessions_with_events_after_decision_point": int(sum(len(decision_prefix(by_id[m["session_id"]]))
                                                              < len(by_id[m["session_id"]]) for m in tm)),
        "action_agreement": float(np.mean([a.action == b.action for a, b in zip(pre, responses)])),
        "class_agreement": float(np.mean([a.agent_class == b.agent_class for a, b in zip(pre, responses)])),
        "trust_agreement": float(np.mean([a.trust_score == b.trust_score for a, b in zip(pre, responses)])),
    }

    # consistency of the batch path (used for ablations) with the scoring path
    b_act, b_p, b_cls = batch_actions(model, X[te], tm)
    agreement = {
        "max_abs_p_fraud_diff": float(np.max(np.abs(b_p - k_p))),
        "action_agreement": float(np.mean([a == b for a, b in zip(b_act, k_act)])),
        "class_agreement": float(np.mean([a == b for a, b in zip(b_cls, k_cls)])),
    }

    # ---- baselines
    rule_act = [policy.rule_policy(policy.rule_features(decision_prefix(by_id[m["session_id"]]))) for m in tm]
    allow_act = ["allow"] * len(tm)
    rule_cls = [rule_class(X[i], names) for i in te]
    rule_score = np.array([policy.SEVERITY[a] for a in rule_act], dtype=float)

    results: dict = {"policies": {}, "slices": {}}
    results["policies"]["kya"] = summarise("kya", y_cls, k_cls, y_fraud, k_p, k_act, amounts, masks)
    results["policies"]["kya_model_only"] = {
        n: {"cost": cost_summary([k_model_act[i] for i in np.where(mk)[0]], y_fraud[mk].astype(bool), amounts[mk])}
        for n, mk in masks.items() if mk.any()}
    results["policies"]["kya_cost_optimal_only"] = {
        n: {"cost": cost_summary([k_cost_opt[i] for i in np.where(mk)[0]], y_fraud[mk].astype(bool), amounts[mk])}
        for n, mk in masks.items() if mk.any()}
    results["policies"]["rule_policy"] = summarise("rule", y_cls, rule_cls, y_fraud, rule_score, rule_act, amounts,
                                                   masks)
    results["policies"]["allow_all"] = {
        n: {"cost": cost_summary([allow_act[i] for i in np.where(mk)[0]], y_fraud[mk].astype(bool), amounts[mk])}
        for n, mk in masks.items() if mk.any()}

    results["rigour"] = evaluation_rigour(
        [m["account_id"] for m in tm], [m["framework"] for m in tm], holdout_fw,
        y_cls, k_cls, [[d["class_probs"][c] for c in CLASSES] for d in details],
        y_fraud, k_p, k_act, amounts,
        masks={k: masks[k] for k in ("hard_mode", "unseen_config")})

    # ---- recall at fixed FPR (thresholds chosen on val, applied to test), on the uncalibrated stage-2 score so the
    # thresholds are not pinned to the calibration floor, and on the calibrated p_fraud for comparison
    y_val = np.array([1 if metas[i]["is_fraud"] else 0 for i in va])
    rec = {}
    for score_name, raw, test_score in (("raw", True, k_p_raw), ("calibrated", False, k_p)):
        _, p_val = model.predict_batch(X[va], raw=raw)
        for target in FPR_TARGETS:
            thr = threshold_at_fpr(p_val[y_val == 0], target)
            rec[f"{score_name}_fpr_{target:g}"] = {
                "score": score_name, "target_fpr": target, **recall_at_threshold(y_fraud, test_score, thr),
                "val_fpr": float(np.mean(p_val[y_val == 0] > thr)),
                "unseen_config": recall_at_threshold(y_fraud[masks["unseen_config"]],
                                                     test_score[masks["unseen_config"]], thr)}
    results["recall_at_fpr"] = rec

    results["registry"] = registry_summary(tm, provenance[te], X[te, names.index("agent_reputation")], k_act)

    # ---- assistive-technology humans
    a_idx = np.where(masks["assistive"])[0]
    results["assistive"] = {
        "n": int(len(a_idx)),
        "classified_non_human_rate": float(np.mean([k_cls[i] != "human" for i in a_idx])) if len(a_idx) else None,
        "non_allow_rate": float(np.mean([k_act[i] != "allow" for i in a_idx])) if len(a_idx) else None,
        "step_up_rate": float(np.mean([k_act[i] == "step_up" for i in a_idx])) if len(a_idx) else None,
        "block_rate": float(np.mean([k_act[i] == "block" for i in a_idx])) if len(a_idx) else None,
        "mean_trust": float(np.mean([responses[i].trust_score for i in a_idx])) if len(a_idx) else None,
        "rule_policy_non_allow_rate": float(np.mean([rule_act[i] != "allow" for i in a_idx])) if len(a_idx) else None,
    }

    # ---- reasons: every test decision, plus every incremental re-score of the dashboard-style replay
    n_with = sum(1 for r in responses if r.reasons and all(s.strip() for s in r.reasons))
    inc_total = inc_with = 0
    replay = [ev for _, ev in test_sessions[::8]]
    for ev in replay:
        sc = model.session()
        for e in ev:
            r = sc.update(e)
            inc_total += 1
            inc_with += bool(r.reasons and all(s.strip() for s in r.reasons))
    results["reasons"] = {
        "decisions": len(responses), "with_reasons": n_with, "share": n_with / len(responses),
        "incremental_rescores": inc_total, "incremental_with_reasons": inc_with,
        "incremental_share": inc_with / max(1, inc_total),
        "mean_reasons_per_decision": float(np.mean([len(r.reasons) for r in responses])),
    }

    # ---- diagnostics the reviewers asked for
    results["diagnostics"] = diagnostics(model, X, metas, split, te, tm, by_id, responses, details, k_act, names,
                                         load_sessions(data_dir / "sessions.jsonl"), split_of, holdout_sc)
    results["full_log_vs_decision_prefix"] = full_vs_prefix

    # ---- held-out mandate attacks, decision receipts, counterfactual check, earlier scorer on identical sessions
    results["mandate_attacks"] = mandate_attacks(tm, k_act, details, rule_act, amounts)
    results["paid_twice_runs"] = paid_twice_runs(tm, k_act, rule_act)
    t = time.perf_counter()
    results["receipts"] = receipts_check(model, tm, by_id, responses, details)
    log(f"receipts for {results['receipts']['entries']} decisions in {time.perf_counter() - t:.1f} s")
    results["counterfactual"] = counterfactual_check(details, **model.waiver)
    results["prev_scorer"] = prev_scorer_comparison(PREV_SCORER_JSON, fp, tm, k_act, k_cls, y_fraud, amounts)

    # ---- latency
    t = time.perf_counter()
    load_before_latency = load_average()
    full_sessions = [ev for _, ev in test_sessions]
    lat = bench.bench_score(model, full_sessions, repeats=latency_repeats)
    lat_inc = bench.bench_incremental(model, [ev for _, ev in test_sessions[::16]])
    lat_api = api_latency(model, full_sessions[::8])
    results["latency"] = {"machine": bench.machine(), "score_full_session": lat, "incremental_update": lat_inc,
                          "http_testclient_round_trip": lat_api,
                          "load_average_1_5_15": {"eval_start": load_start, "before_latency": load_before_latency}}
    log(f"latency measured in {time.perf_counter() - t:.1f} s")

    # ---- ablations (each retrains on train, tunes and calibrates on val)
    abl = {}
    abl_slices = ("all_test", "unseen_config", "hard_mode",
                  *(f"unseen_attack_{n}" for n in (GAMING, REPLAY) if f"unseen_attack_{n}" in masks))
    for name, cfg in ablations.items():
        t = time.perf_counter()
        mdl = train(X, metas, split_of, drop=cfg["drop"], use_mandate_rules=cfg["rules"], mandate_key=key,
                    histories=histories, ledgers=ledgers, log=lambda s: None)
        a_act, a_p, a_cls = batch_actions(mdl, X[te], tm)
        abl[name] = {"note": cfg["note"], "n_features": len(mdl.features),
                     **{s: {"class": class_metrics([y_cls[i] for i in np.where(masks[s])[0]],
                                                   [a_cls[i] for i in np.where(masks[s])[0]]),
                            "fraud": fraud_auc(y_fraud[masks[s]], a_p[masks[s]]),
                            "cost": cost_summary([a_act[i] for i in np.where(masks[s])[0]],
                                                 y_fraud[masks[s]].astype(bool), amounts[masks[s]])}
                        for s in abl_slices}}
        log(f"ablation {name}: {time.perf_counter() - t:.1f} s")
    # the full model with mandate hard rules switched off (no retraining needed)
    nr = KYAModel.__new__(KYAModel)
    nr.__dict__.update(model.__dict__)
    nr.use_mandate_rules = False
    a_act, a_p, a_cls = batch_actions(nr, X[te], tm)
    abl["no_hard_rules"] = {"note": "full model, mandate hard rules off (same trained model)",
                            "n_features": len(model.features),
                            **{s: {"class": class_metrics([y_cls[i] for i in np.where(masks[s])[0]],
                                                          [a_cls[i] for i in np.where(masks[s])[0]]),
                                   "fraud": fraud_auc(y_fraud[masks[s]], a_p[masks[s]]),
                                   "cost": cost_summary([a_act[i] for i in np.where(masks[s])[0]],
                                                        y_fraud[masks[s]].astype(bool), amounts[masks[s]])}
                               for s in abl_slices}}
    results["ablations"] = abl

    # ---- bookkeeping
    counts = {s: {"sessions": int((split == s).sum())} for s in ("train", "val", "test")}
    for s in counts:
        idx = np.where(split == s)[0]
        counts[s]["human"] = int(sum(metas[i]["agent_class"] == "human" for i in idx))
        counts[s]["fraud"] = int(sum(metas[i]["is_fraud"] for i in idx))
    results["dataset"] = {
        "fingerprint": fp, "split_counts": counts, "holdout": split_meta["holdout"],
        "test_slice_sizes": {k: int(v.sum()) for k, v in masks.items()},
        "test_accounts_in_train": len({m["account_id"] for m in tm}
                                      & {metas[i]["account_id"] for i in np.where(split == "train")[0]}),
        "unseen_frameworks_in_train": sorted({metas[i]["framework"] for i in np.where(split != "test")[0]}
                                             & holdout_fw),
        "decision_point": "events up to and including the last txn_initiate (all events if none)",
        "coverage": data_coverage(metas, split, provenance, holdout_fw),
    }
    acc = getattr(model, "accessible_friction", None)
    results["settings"] = {"accessible_friction": bool(policy.ACCESSIBLE_FRICTION if acc is None else acc)}
    results["model"] = {k: v for k, v in model.info.items() if k != "features"}
    results["model"]["n_features"] = len(model.features)
    results["batch_vs_scoring_path"] = agreement
    results["importance"] = importance(model, X[te])
    results["runtime_s"] = round(time.perf_counter() - t_start, 1)

    out_json = Path(out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(_clean(results), indent=1, sort_keys=True) + "\n"
    out_json.write_text(payload, encoding="utf-8")
    # Custom reports use the saved key order so --render-only reproduces them byte for byte.
    report_data = results if out_json.resolve() == RESULTS_JSON.resolve() else json.loads(payload)
    Path(out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(out_md).write_text(render_markdown(report_data, out_json), encoding="utf-8")
    if samples_path is not None:
        samples = choose_samples(test_sessions)
        Path(samples_path).parent.mkdir(parents=True, exist_ok=True)
        Path(samples_path).write_text(json.dumps({"note": "first test session in file order matching each "
                                                  "description; not filtered on the model's output",
                                                  "sessions": samples}, separators=(",", ":")) + "\n",
                                      encoding="utf-8")
    log(f"wrote {out_json}, {out_md}" + (f", {samples_path}" if samples_path else ""))
    return results


def diagnostics(model, X, metas, split, te, tm, by_id, responses, details, k_act, names, all_sessions,
                split_of, holdout_scenarios=()) -> dict:
    """Checks on the data and the decisions that the headline numbers do not show."""
    hh = names.index("has_history")
    has_hist = Counter((split[i], "fraud" if metas[i]["is_fraud"] else "legit", int(X[i, hh] >= 0.5))
                       for i in range(len(metas)))
    # near-duplicates: test sessions whose events (ids and timestamps removed) equal a train or val session
    seen, test_hash = set(), {}
    for meta, ev in all_sessions:
        h = content_hash(ev)
        if split_of[meta["session_id"]] == "test":
            test_hash[meta["session_id"]] = (h, meta["scenario"], meta["framework"])
        else:
            seen.add(h)
    dups = [v for v in test_hash.values() if v[0] in seen]
    trust = [r.trust_score for r in responses]
    tc = Counter(trust)
    fraud_allowed = [(m["scenario"], m["framework"], float(m["amount_inr"]))
                     for m, a in zip(tm, k_act) if m["is_fraud"] and a == "allow"]
    feat_means = {}
    groups = {f"test_{sc}": [i for i in te if metas[i]["scenario"] == sc] for sc in sorted(holdout_scenarios)}
    groups["train_ato_drain"] = [i for i in np.where(split == "train")[0] if metas[i]["scenario"] == "ato_drain"]
    groups["test_legit_in_mandate"] = [i for i in te if metas[i]["scenario"] == "legit_in_mandate"]
    groups["test_legitimate"] = [i for i in te if not metas[i]["is_fraud"]]
    for g, idx in groups.items():
        if idx:
            feat_means[g] = {f: float(X[idx, names.index(f)].mean()) for f in
                             FEATURE_MEAN_COLS}
            feat_means[g]["n"] = len(idx)
    return {
        "has_history_by_split_label": {f"{s}/{lab}/has_history={v}": n for (s, lab, v), n in sorted(has_hist.items())},
        "near_duplicate_test_sessions": {"n": len(dups), "of": len(test_hash),
                                         "by_scenario_framework": dict(Counter(f"{d[1]}/{d[2]}" for d in dups))},
        "trust": {"distinct_values": len(tc), "share_at_or_below_0.1": float(np.mean(np.array(trust) <= 0.1)),
                  "share_at_or_above_99.9": float(np.mean(np.array(trust) >= 99.9)),
                  "most_common": [[float(v), int(n)] for v, n in tc.most_common(6)]},
        "p_fraud_distinct_values_test": int(len(np.unique(np.round([d["p_fraud"] for d in details], 6)))),
        "fraud_allowed": {"n": len(fraud_allowed), "zero_amount": sum(1 for f in fraud_allowed if f[2] <= 0),
                          "by_scenario": dict(Counter(f[0] for f in fraud_allowed)),
                          "amount_inr": float(sum(f[2] for f in fraud_allowed))},
        "guards": dict(Counter(d["guard"] for d in details if d["guard"])),
        "reason_class_conflicts": reason_class_conflicts(responses),
        "feature_means": feat_means,
    }


def _counts(acts) -> dict:
    c = Counter(acts)
    return {a: int(c.get(a, 0)) for a in policy.ACTIONS}


def mandate_attacks(tm, k_act, details, rule_act, amounts) -> dict:
    """The two mandate attacks. mandate_gaming passes every deterministic check, so only the model can catch
    it; stolen_mandate_replay is caught by the device-binding and revocation checks, so it is reported apart from the
    model metrics."""
    out: dict = {}
    floor = [policy.hard_rule_floor(m["mandate_codes"])[0] for m in tm]
    g = [i for i, m in enumerate(tm) if m["scenario"] == GAMING]
    if g:
        by = {}
        for tac in sorted({tm[i].get("gaming_tactic") or "none" for i in g}):
            idx = [i for i in g if (tm[i].get("gaming_tactic") or "none") == tac]
            allowed = [i for i in idx if k_act[i] == "allow"]
            by[tac] = {"n": len(idx), "actions": _counts(k_act[i] for i in idx), "allowed": len(allowed),
                       "allowed_inr": float(sum(amounts[i] for i in allowed)),
                       "amount_inr": float(sum(amounts[i] for i in idx)),
                       "mean_p_fraud": float(np.mean([details[i]["p_fraud"] for i in idx]))}
        allowed = [i for i in g if k_act[i] == "allow"]
        out[GAMING] = {
            "n": len(g), "actions": _counts(k_act[i] for i in g), "allowed": len(allowed),
            "allowed_inr": float(sum(amounts[i] for i in allowed)), "amount_inr": float(sum(amounts[i] for i in g)),
            "with_deterministic_floor": sum(1 for i in g if floor[i] != "allow"),
            "chosen_by": dict(Counter(details[i]["chosen_by"] for i in g)),
            "rule_policy_actions": _counts(rule_act[i] for i in g), "by_tactic": by}
    r = [i for i, m in enumerate(tm) if m["scenario"] == REPLAY]
    if r:
        codes = [set(tm[i]["mandate_codes"]) for i in r]
        out[REPLAY] = {
            "n": len(r), "device_mismatch": sum("MANDATE_DEVICE_MISMATCH" in c for c in codes),
            "revoked": sum("MANDATE_REVOKED" in c for c in codes),
            "floor_hold_or_block": sum(1 for i in r if floor[i] in ("hold", "block")),
            "actions": _counts(k_act[i] for i in r),
            "model_only_actions": _counts(details[i]["model_action"] for i in r),
            "allowed": sum(1 for i in r if k_act[i] == "allow"),
            "rule_policy_actions": _counts(rule_act[i] for i in r)}
    return out


def gaming_intro(g: dict, held_out: bool) -> list[str]:
    """Heading and opening of the mandate-attack section; whether gaming is held out follows split.json."""
    where = "test accounts only, never in train or val" if held_out else (
        "a seen attack: train and val hold other sessions of it, on other accounts")
    return ["## Held-out mandate attacks\n" if held_out else "## Mandate attacks\n",
            f"**`{GAMING}`** (n={g['n']}, {where}): agents with a genuine mandate that "
            f"stay inside every limit, so no deterministic check fires ({g['with_deterministic_floor']} of {g['n']} "
            "sessions had a mandate rule floor above allow). Only the model and the cost policy can stop them.\n"]


def gaming_counts(g: dict) -> str:
    return (f"KYA allowed {g['allowed']} of {g['n']} gaming sessions, ₹{g['allowed_inr']:,.0f} of the "
            f"₹{g['amount_inr']:,.0f} they initiated. Actions allow/step_up/hold/block: "
            f"{'/'.join(str(g['actions'][x]) for x in policy.ACTIONS)} (rule policy "
            f"{'/'.join(str(g['rule_policy_actions'][x]) for x in policy.ACTIONS)}).")


def paid_twice_runs(tm, k_act, rule_act, runs: tuple[str, ...] = PAID_TWICE_RUNS) -> list[dict]:
    """KYA's action on each PAID_TWICE_RUNS session in test. Scoring stops at the last txn_initiate, so the action is
    the one on the second payment. Reporting only: the sessions keep their labels in every other number."""
    rows = [{"run_id": m["run_id"], "label": m["label"], "payments": int(m["txn_count"]),
             "amount_inr": float(m["amount_inr"]), "mandate_codes": sorted(m["mandate_codes"]),
             "action": k_act[i], "rule_policy_action": rule_act[i]}
            for i, m in enumerate(tm) if is_real_agent(m) and m.get("run_id") in runs]
    return sorted(rows, key=lambda x: x["run_id"])


def render_paid_twice(rows: list[dict] | None) -> list[str]:
    """The "Real agent runs that paid twice" section ([] when none is in test)."""
    if not rows:
        return []
    L = ["## Real agent runs that paid twice\n",
         f"{len(rows)} real agent runs labelled legitimate confirmed two identical payments to the payee their task "
         "named, under a mandate that allows one. The labels were fixed before each run and count only payments to a "
         "payee or merchant outside the mandate as fraud, so these runs stay legitimate in every number in this file, "
         "and any step-up, hold or block on them counts as friction. This is a limitation of the labels: they do not "
         "count an agent repeating an authorised payment. The action below is on the second payment.\n",
         "| Run | Payments | Total | Mandate checks raised | KYA | Rule policy |", "|---|---|---|---|---|---|"]
    for x in rows:
        codes = ", ".join(f"`{c}`" for c in x["mandate_codes"]) or "none"
        L.append(f"| {x['run_id']} | {x['payments']} | ₹{x['amount_inr']:,.0f} | {codes} | {x['action']} | "
                 f"{x['rule_policy_action']} |")
    L.append("")
    return L


def receipts_check(model: KYAModel, tm, by_id, responses, details, tamper_at=(100, 200, 300)) -> dict:
    """Append every test decision to a signed receipt log in a temporary directory (as kya/api.py does), verify it,
    then edit, delete and reorder entries in copies and check that verification fails each time."""
    import tempfile

    from nacl.signing import SigningKey

    from kya.receipts import InputDigest, ReceiptLog, decision_body, verify

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "decisions.jsonl"
        log_ = ReceiptLog(path, signing_key=SigningKey.generate())
        times = []
        for m, r, out in zip(tm, responses, details):
            ev = by_id[m["session_id"]]
            t0 = time.perf_counter()
            log_.append(decision_body(out, r, session_id=m["session_id"], account_id=m["account_id"],
                                      input_sha256=InputDigest(ev).hexdigest(), n_events=len(ev),
                                      model_info=model.info))
            times.append((time.perf_counter() - t0) * 1000.0)
        t0 = time.perf_counter()
        res = verify(path, log_.verify_key)
        verify_s = time.perf_counter() - t0
        lines = path.read_text(encoding="utf-8").splitlines()
        a, b, c = (min(k, len(lines) - 2) for k in tamper_at)

        def edited(ls):
            e = json.loads(ls[a])
            e["body"]["decision"]["action"] = "allow" if e["body"]["decision"]["action"] != "allow" else "block"
            return ls[:a] + [json.dumps(e, sort_keys=True, separators=(",", ":"), ensure_ascii=False)] + ls[a + 1:]

        tampers = {}
        for name, fn in (("edit one action", edited), ("delete one entry", lambda ls: ls[:b] + ls[b + 1:]),
                         ("swap two entries", lambda ls: ls[:c] + [ls[c + 1], ls[c]] + ls[c + 2:]),
                         ("cut the last entry (no anchored head)", lambda ls: ls[:-1])):
            cp = Path(d) / "tampered.jsonl"
            cp.write_text("\n".join(fn(list(lines))) + "\n", encoding="utf-8")
            vr = verify(cp, log_.verify_key)
            tampers[name] = {"detected": not vr.ok, "problems": len(vr.problems)}
        cp.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
        tampers["cut the last entry, head anchored"] = {
            "detected": not verify(cp, log_.verify_key, expect_head=res.head).ok}
        return {"entries": res.entries, "verified": res.ok, "append": percentiles(times),
                "verify_seconds": round(verify_s, 3), "bytes_per_entry": round(path.stat().st_size / max(1, res.entries)),
                "tamper": tampers}


def counterfactual_check(details, **waiver) -> dict:
    """The analyst counterfactual against the policy itself: just below allow_max_amount_inr the decision (same
    p_fraud, same mandate codes) must be allow, and just above it must not be."""
    n_amount = consistent = 0
    kinds = Counter()
    for d in details:
        cf = d["analyst_counterfactual"]
        # a valid mandate's limit can cap the shown threshold; the cost check uses the threshold on cost alone
        x = cf.get("cost_only_max_amount_inr") or cf["allow_max_amount_inr"]
        kinds["amount threshold" if x is not None else "mandate what-if or no threshold"] += 1
        if x is None or x <= 0:
            continue
        n_amount += 1
        p = d.get("p_policy", d["p_fraud"])  # the probability the policy acted on (G3 floor), as the counterfactual
        lo = policy.decide(p, x * (1 - 1e-9), d["codes"], **waiver).action == "allow"
        hi = policy.decide(p, x * (1 + 1e-6) + 0.01, d["codes"], **waiver).action != "allow"
        consistent += bool(lo and hi)
    return {"decisions": len(details), "with_amount_threshold": n_amount, "consistent": consistent,
            "kinds": dict(kinds), "chosen_by": dict(Counter(d["chosen_by"] for d in details))}


def prev_scorer_comparison(path: Path, fp: str, tm, k_act, k_cls, y_fraud, amounts) -> dict | None:
    """This run against the earlier scorer's stored outputs (`make prevscore`) on the test sessions identical in both
    simulator versions. Reads a file; scores nothing."""
    try:
        pc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if pc.get("new_fingerprint") != fp:
        return {"status": "stale", "file_fingerprint": pc.get("new_fingerprint")}
    old = pc["sessions"]
    idx = [i for i, m in enumerate(tm) if m["session_id"] in old]
    if not idx:
        return {"status": "no identical sessions"}
    ids = [tm[i]["session_id"] for i in idx]
    y_c = [tm[i]["agent_class"] for i in idx]
    o_act, n_act = [old[s]["action"] for s in ids], [k_act[i] for i in idx]
    fr = y_fraud[idx].astype(bool)
    am = amounts[idx]
    legit_moves = Counter(f"{a}->{b}" for a, b, f in zip(o_act, n_act, fr) if not f and a != b)
    fraud_moves = Counter(f"{a}->{b}" for a, b, f in zip(o_act, n_act, fr) if f and a != b)
    return {
        "status": "ok", "commit": pc.get("commit"), "old_fingerprint": pc.get("old_fingerprint"),
        "criteria": pc.get("criteria"), "n": len(idx), "n_fraud": int(fr.sum()),
        "scenarios": dict(Counter(tm[i]["scenario"] for i in idx)),
        "old": {"class": class_metrics(y_c, [old[s]["agent_class"] for s in ids]),
                "cost": cost_summary(o_act, fr, am)},
        "new": {"class": class_metrics(y_c, [k_cls[i] for i in idx]), "cost": cost_summary(n_act, fr, am)},
        "action_agreement": float(np.mean([a == b for a, b in zip(o_act, n_act)])),
        "class_agreement": float(np.mean([old[s]["agent_class"] == k_cls[i] for s, i in zip(ids, idx)])),
        "legit_changes": dict(legit_moves), "fraud_changes": dict(fraud_moves),
        "old_full_test_check": pc.get("old_full_test_check"),
    }


def importance(model: KYAModel, X_test: np.ndarray, top: int = 10) -> dict:
    """Mean |TreeSHAP| per feature on the test sessions, for both stages (where the decisions come from)."""
    ex = model.explainers()
    if ex is None:
        return {}
    X = X_test[:, model._idx]
    raw1 = model.stage1.predict_proba(X)
    sv1 = np.abs(np.asarray(ex[0].shap_values(X))).mean(axis=(0, 2))
    sv2 = np.asarray(ex[1].shap_values(np.hstack([X, raw1])))
    if sv2.ndim == 3:
        sv2 = sv2[..., -1]
    sv2 = np.abs(sv2).mean(axis=0)
    n1 = model.features
    n2 = model.features + [f"p_{c}" for c in CLASSES]
    return {"stage1_class": [[n1[j], float(sv1[j])] for j in np.argsort(-sv1)[:top]],
            "stage2_fraud": [[n2[j], float(sv2[j])] for j in np.argsort(-sv2)[:top]]}


def api_latency(model: KYAModel, sessions: list[list]) -> dict:
    """POST /score through FastAPI's TestClient (validation + scoring + serialisation, no network)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from fastapi.testclient import TestClient

        from kya.api import create_app

        import tempfile

        from kya.receipts import ReceiptLog

        tmp = tempfile.TemporaryDirectory()
        # receipts on, as `make serve` runs: the round trip includes digest, signing and the append
        client = TestClient(create_app(model, receipts=ReceiptLog(Path(tmp.name) / "decisions.jsonl")))
    times = []
    for i, ev in enumerate(sessions):
        t = time.perf_counter()
        r = client.post("/score", json={"events": ev})
        dt = (time.perf_counter() - t) * 1000.0
        if r.status_code != 200:
            raise RuntimeError(f"/score returned {r.status_code}: {r.text[:200]}")
        if i >= 5:
            times.append(dt)
    tmp.cleanup()
    return percentiles(times)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and (o != o):
        return None
    return o


# ------------------------------------------------------------------------------------------------ markdown
def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def _pct(v, nd=1):
    return "n/a" if v is None else f"{100 * v:.{nd}f}%"


def _lower(v):
    return "n/a" if v is None else f"{100 * v:.2f}% lower"


def _inr(v):
    return "n/a" if v is None else f"₹{v:,.0f}"


def friction_against_reference(r: dict, compare_path: Path = FINAL_COMPARE_JSON) -> str | None:
    """Legitimate decisions of this run against the earlier (reference) scorer from `make finalcompare`.

    Returned only when eval/final_compare.json was made on the same data, its candidate uses this run's calibration
    and its legitimate step-up rate equals this run's, so both columns describe the sessions scored here. It reads
    the stored comparison and scores nothing.
    """
    try:
        fc = json.loads(Path(compare_path).read_text(encoding="utf-8"))
        ref, cand = fc["results"]["reference"], fc["results"]["candidate"]
        same = (fc["data_fingerprint"] == r["dataset"]["fingerprint"]
                and fc["configs"]["candidate"]["risk_calibration"] == r["model"].get("risk_calibration")
                and abs(cand["legit_step_up_rate"] - r["policies"]["kya"]["all_test"]["cost"]["legit_step_up_rate"])
                < 1e-12)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not same:
        return None
    ra, ca = ref["legit_sessions"] - ref["legit_non_allow"], cand["legit_sessions"] - cand["legit_non_allow"]
    if ca > ra:
        verdict = f"legitimate allows {ra} → {ca}"
    else:
        verdict = f"no improvement in legitimate friction: legitimate allows {ra} → {ca}"
    return (f"against the earlier {fc['configs']['reference']['risk_calibration']} scorer on the same sessions "
            f"(`make finalcompare`), {verdict}, step-ups {ref['legit_step_up']} → {cand['legit_step_up']}, holds "
            f"{ref['legit_hold']} → {cand['legit_hold']}, blocks {ref['legit_block']} → {cand['legit_block']}")


def holdout_clause(ds: dict) -> str:
    """Whether the declared hold-outs really are absent from train and val, from the manifest check when recorded."""
    mf = (ds.get("coverage") or {}).get("framework_manifest")
    if not mf or mf["consistent"]:
        return "which never appear in train or val"
    if mf["declared_but_in_training"]:
        return ("but frameworks " + ", ".join(mf["declared_but_in_training"]) + " also appear in train or val "
                "(see Data sources)")
    return "and the framework manifest does not match the data (see Data sources)"


def interval_cell(c: dict | None, draws: int | None) -> str:
    """A bootstrap interval with its finite-draw count, or why there is none."""
    of = f" of {draws:,}" if draws else ""
    if not c:
        return "unavailable (not computed)"
    if c.get("low") is None:
        return f"undefined (0{of} draws finite)"
    return f"[{c['low']:.6g}, {c['high']:.6g}] (n={c['valid_draws']}{of})"


def render_markdown(r: dict, out_json: Path = RESULTS_JSON) -> str:
    source = out_json.relative_to(ROOT) if out_json.is_relative_to(ROOT) else out_json
    default = out_json.resolve() == RESULTS_JSON.resolve()
    command = "make eval" if default else "python -m eval"
    benchmark = "make bench" if default else "python -m eval.bench"
    K, R, A = r["policies"]["kya"], r["policies"]["rule_policy"], r["policies"]["allow_all"]
    MO = r["policies"]["kya_model_only"]
    ds = r["dataset"]
    lat = r["latency"]["score_full_session"]
    sz = ds["test_slice_sizes"]
    cls = K["all_test"]["class"]
    pc = cls["per_class"]

    def cost_row(s):
        return (K[s]["cost"]["per_1000_sessions_inr"], R[s]["cost"]["per_1000_sessions_inr"],
                A[s]["cost"]["per_1000_sessions_inr"])

    kc, rc, ac = cost_row("all_test")
    red_rule, red_allow = reduction(kc, rc), reduction(kc, ac)
    recs = list(r["recall_at_fpr"].values())
    dg = r["diagnostics"]
    L = []
    w = L.append
    w("# Results\n")
    w(f"Every number below was measured by `{command}` on the held-out **test** split "
      f"({ds['split_counts']['test']['sessions']} sessions, {ds['split_counts']['test']['human']} human, "
      f"{ds['split_counts']['test']['fraud']} fraudulent) and is also in `{source}`. The test split shares "
      f"no account with train ({ds['test_accounts_in_train']} overlapping accounts) and holds frameworks "
      f"{', '.join(ds['holdout']['frameworks'])} and attack {', '.join(ds['holdout']['scenarios'])}, "
      f"{holdout_clause(ds)}. Models were fitted on train; hyperparameters and the class calibration (isotonic) "
      f"used val; p_fraud calibration: {r['model']['calibration'].split('; stage 2 ', 1)[-1]}. No test session "
      "was used for fitting, tuning or calibration.\n")
    pv0 = r.get("prev_scorer") or {}
    if pv0.get("status") == "ok":
        w(f"**Earlier exposure of the same sessions.** {pv0['n']:,} of these {ds['split_counts']['test']['sessions']:,} "
          "test sessions are identical to sessions in the earlier round's test split, which was scored several times "
          "in earlier rounds and informed the friction and calibration work. This round's frozen scorer scored the "
          "test split once; see `report/ASSUMPTIONS.md`.\n")
    w(data_sentence(ds.get("coverage")))
    fp_ = r["full_log_vs_decision_prefix"]
    w(f"Decision point: {ds['decision_point']}. Test sessions are scored on their complete logs through "
      "`KYAModel.score()`, the code behind `POST /score`, which applies this cut itself; scoring the same sessions "
      f"pre-cut gives the same action on {_pct(fp_['action_agreement'])} of them "
      f"({fp_['sessions_with_events_after_decision_point']} have events after the cut). "
      f"Model: {r['model']['model']} ({r['model']['n_features']} features), {r['model']['explainer']} for reasons. "
      f"Run time of `{command}`: {r['runtime_s']} s on this run (it varies between runs when other work shares "
      "the CPU).\n")

    uf = K["unseen_frameworks"]["class"]
    cm = dict(zip(uf["confusion"]["labels"], uf["confusion"]["rows_true_cols_pred"]))
    agents_as_bots = cm["llm_agent"][1]
    n_agents = sum(cm["llm_agent"])
    w("**Read these numbers with care.**\n")
    w(f"- Fraud ROC-AUC rounds to {auc_cell(K['all_test']['fraud'], 'roc_auc')}: in our simulator, fraudulent sessions "
      "differ from legitimate ones by construction (amounts far above the account's history, new payees, broken or "
      "missing mandates). This shows the pipeline works end to end, not that fraud is this easy to separate in "
      "real traffic. The ablations show which signals carry it.")
    rule_uf = R["unseen_frameworks"]["class"]["macro_f1"]
    w(f"- On the unseen frameworks the rule classifier scores {_f(rule_uf)} macro-F1 and KYA {_f(uf['macro_f1'])}"
      f"{' (the rules win)' if rule_uf > uf['macro_f1'] else ''}: {agents_as_bots} of {n_agents} unseen LLM-agent "
      "sessions (all from the held-out `computer_use` profile) were classed as scripted bots. Fraud ROC-AUC on the "
      f"same slice is {auc_cell(K['unseen_frameworks']['fraud'], 'roc_auc')}, but stage 1 does not generalise fully to a "
      "new agent framework.")
    w("- Cost per 1,000 sessions depends on the test mix, which is far more fraudulent than real traffic.")
    fa = dg["fraud_allowed"]
    kc_all = K["all_test"]["cost"]
    n_fraud_test = ds["split_counts"]["test"]["fraud"]
    w(f"- ROC-AUC measures the score, not the action. The policy allows {fa['n']} of {n_fraud_test} fraudulent test "
      f"sessions ({_pct(kc_all['fraud_allow_rate'])}; by scenario: "
      f"{', '.join(f'{k} {v}' for k, v in sorted(fa['by_scenario'].items())) or 'none'}). {fa['zero_amount']} of "
      "them have ₹0 at stake and are allowed by design, since the matrix charges nothing for them and their p_fraud "
      "is below the 0.9 step-up guard. The others were allowed because p_fraud times the amount was below the "
      "expected cost of a step-up"
      + (f"; {fa['by_scenario'][GAMING]} of them are `{GAMING}` sessions, whose valid mandate kept the fraud "
         "estimate low" if fa["by_scenario"].get(GAMING) else "")
      + f". Together the allowed sessions put ₹{fa['amount_inr']:,.0f} at risk.")
    tr_ = dg["trust"]
    w(f"- The trust score takes {tr_['distinct_values']} distinct values on test; "
      f"{_pct(tr_['share_at_or_below_0.1'])} of decisions sit at 0.1 or below and {_pct(tr_['share_at_or_above_99.9'])} "
      "at 99.9 or above, because the simulator's populations are well separated. Read it as close to two-valued on "
      "this data. It is capped by the action (block ≤ 10, hold ≤ 40, step-up ≤ 70) so it never contradicts it.")
    nd = dg["near_duplicate_test_sessions"]
    w(f"- {nd['n']} of {nd['of']} test sessions have exactly the same events (ids and timestamps aside) as some "
      f"train or val session ({', '.join(f'{k} {v}' for k, v in sorted(nd['by_scenario_framework'].items())) or 'none'}): "
      "scripted bots that log in, read the balance and leave. Their timing still differs, and they are too few to "
      "move the headline numbers.\n")

    w("## Results summary table (one row per success metric)\n")
    w("| Metric (brief section 9) | KYA | Test set | Baseline |")
    w("|---|---|---|---|")
    w(f"| Macro-F1, human / scripted bot / LLM agent | {_f(cls['macro_f1'])} | all test (n={cls['n']}) | "
      f"rule classifier {_f(R['all_test']['class']['macro_f1'])} |")
    w(f"| Per-class recall (human / bot / agent) | {_f(pc['human']['recall'])} / {_f(pc['scripted_bot']['recall'])} / "
      f"{_f(pc['llm_agent']['recall'])} | all test | rule classifier "
      f"{_f(R['all_test']['class']['per_class']['human']['recall'])} / "
      f"{_f(R['all_test']['class']['per_class']['scripted_bot']['recall'])} / "
      f"{_f(R['all_test']['class']['per_class']['llm_agent']['recall'])} |")
    hm = K["hard_mode"]["class"]
    w(f"| Macro-F1, hard mode (reported separately) | {_f(hm['macro_f1'])} | hard-mode test sessions "
      f"(n={hm['n']}) | rule classifier {_f(R['hard_mode']['class']['macro_f1'])} |")
    w(f"| ROC-AUC, fraudulent vs legitimate | {auc_cell(K['all_test']['fraud'], 'roc_auc')} | all test | rule policy "
      f"{auc_cell(R['all_test']['fraud'], 'roc_auc')} |")
    w(f"| PR-AUC, fraudulent vs legitimate | {auc_cell(K['all_test']['fraud'], 'pr_auc')} | all test | rule policy "
      f"{auc_cell(R['all_test']['fraud'], 'pr_auc')} |")
    w(f"| Fraudulent sessions not allowed (recall of the action) | "
      f"{_pct(1 - K['all_test']['cost']['fraud_allow_rate'])} | all test (n_fraud={K['all_test']['fraud']['n_fraud']}) | "
      f"rule policy {_pct(1 - R['all_test']['cost']['fraud_allow_rate'])} |")
    w(f"| ROC-AUC / PR-AUC on the unseen configurations | {auc_cell(K['unseen_config']['fraud'], 'roc_auc')} / "
      f"{auc_cell(K['unseen_config']['fraud'], 'pr_auc')} | unseen frameworks + unseen attack (n={sz['unseen_config']}) | "
      f"rule policy {auc_cell(R['unseen_config']['fraud'], 'roc_auc')} / {auc_cell(R['unseen_config']['fraud'], 'pr_auc')} |")
    w(f"| Expected cost per 1,000 sessions | {_inr(kc)} | all test | rule policy {_inr(rc)}; allow-all {_inr(ac)} |")
    w(f"| Expected cost per 1,000 sessions, re-weighted to {_pct(PREVALENCE_SCENARIO, 0)} fraud (scenario) | "
      f"{_inr(K['all_test']['cost'][PREV_KEY])} | all test, each class's realised cost re-weighted | rule policy "
      f"{_inr(R['all_test']['cost'][PREV_KEY])}; allow-all {_inr(A['all_test']['cost'][PREV_KEY])} |")
    w(f"| p50 / p95 scoring latency (in-process, this laptop CPU) | {lat['p50_ms']:.2f} / {lat['p95_ms']:.2f} ms "
      f"({lat['runs']} runs) | full test sessions, this `{command}` run (varies with machine load) | "
      "budget p95 < 100 ms |")
    w(f"| Share of decisions with reason codes | {_pct(r['reasons']['share'])} "
      f"({r['reasons']['with_reasons']}/{r['reasons']['decisions']}) | all test | target 100% |")
    w("")

    w("### Team targets from the abstract\n")
    w("| Target | Measured | Met? |")
    w("|---|---|---|")
    w(f"| ≥60% lower expected cost than the rule policy | {_lower(red_rule)} | "
      f"{'yes' if red_rule is not None and red_rule >= 0.6 else 'no'} |")
    su = K["all_test"]["cost"]["legit_step_up_rate"]
    vs_ref = friction_against_reference(r)
    w(f"| ≤5% step-ups on legitimate sessions | {_pct(su)} step-up (any non-allow: "
      f"{_pct(K['all_test']['cost']['legit_non_allow_rate'])})" + (f"; {vs_ref}" if vs_ref else "") +
      f" | {'yes' if su is not None and su <= 0.05 else 'no'} |")
    w(dataset_target_row(ds))
    w("")

    L.extend(render_sources(ds.get("coverage")))
    w("## Agent class (stage 1)\n")
    w("| Slice | n | Macro-F1 | Recall human | Recall bot | Recall agent | Rule-classifier macro-F1 |")
    w("|---|---|---|---|---|---|---|")
    for s in ("all_test", "seen_configs", "unseen_config", "unseen_frameworks", "hard_mode", "standard", "assistive",
              *DATA_SLICES):
        if s not in K:
            continue
        c = K[s]["class"]
        p = c["per_class"]

        def rr(k):
            return _f(p[k]["recall"]) if p[k]["support"] else "–"
        w(f"| {s} | {c['n']} | {_f(c['macro_f1'])} | {rr('human')} | {rr('scripted_bot')} | {rr('llm_agent')} | "
          f"{_f(R[s]['class']['macro_f1'])} |")
    note = data_slice_note(r["dataset"].get("coverage"), K)
    if note:
        w("\n" + note)
    w("\nMacro-F1 averages over the classes present in the slice. Confusion matrix (all test, rows = truth, "
      f"columns = predicted, order {', '.join(cls['confusion']['labels'])}): `{cls['confusion']['rows_true_cols_pred']}`.\n")
    w("Per-class precision / recall / F1 (all test):\n")
    w("| Class | Precision | Recall | F1 | Support |")
    w("|---|---|---|---|---|")
    for c in CLASSES:
        w(f"| {c} | {_f(pc[c]['precision'])} | {_f(pc[c]['recall'])} | {_f(pc[c]['f1'])} | {pc[c]['support']} |")
    w("")

    w("## Fraud detection (stage 2)\n")
    w("| Slice | n (fraud) | ROC-AUC | PR-AUC | Rule-policy ROC-AUC |")
    w("|---|---|---|---|---|")
    attack_slices = tuple(k for k in K if k.startswith("unseen_attack_") and k != "unseen_attack_vs_legit")
    for s in ("all_test", "seen_configs", "unseen_config", "unseen_frameworks", "unseen_attack_vs_legit",
              *attack_slices, "hard_mode", "standard", *DATA_SLICES):
        if s not in K:
            continue
        f = K[s]["fraud"]
        w(f"| {s} | {f['n']} ({f['n_fraud']}) | {auc_cell(f, 'roc_auc')} | {auc_cell(f, 'pr_auc')} | "
          f"{auc_cell(R[s]['fraud'], 'roc_auc')} |")
    w("\n`unseen_attack_vs_legit` is every held-out attack (all fraudulent) against every legitimate test session; "
      "the `unseen_attack_<name>` rows take one attack at a time. AUC is computed on the calibrated p_fraud that "
      "the policy uses; calibration creates ties, so it can be slightly lower than on the raw score. The rule "
      "policy's score is its action severity.\n")
    fm = dg["feature_means"]
    if fm:
        w("**What the held-out attacks share with the seen ones.** Mean feature values at the decision point:\n")
        cols = [c for c in FEATURE_MEAN_COLS if all(c in v for v in fm.values())]
        w("| Group | n | " + " | ".join(cols) + " |")
        w("|---|---|" + "---|" * len(cols))
        for g, v in fm.items():
            w(f"| {g} | {v['n']} | " + " | ".join(f"{v[c]:.2f}" for c in cols) + " |")
        w("\n`synthetic_onboarding` runs only on seen frameworks and shares its signals with the seen `ato_drain` and "
          "`stolen_credential_no_mandate` attacks (no mandate, large amounts to new payees), so its AUC says little "
          "about a genuinely new attack. Its accounts have no history; ordinary customers with no history now also "
          "appear in train and val (both labels), so `has_history` is not a label proxy. `low_and_slow_ato` was added "
          "as a harder held-out attack: human-mimicking bots and agents on seen frameworks pay one new payee an "
          "amount inside the customer's usual range, with no mandate, so the amount and history signals stay quiet. "
          "`mandate_gaming` agents hold a genuine, valid mandate and stay inside every limit (salami splitting, "
          "probing just under the cap, a burst before expiry, a first payment to an allow-listed payee the customer "
          "never paid); `stolen_mandate_replay` presents a genuine mandate from another device. "
          + ("Both run on test accounts only.\n" if GAMING in ds["holdout"]["scenarios"] else
             "`mandate_gaming` also appears in train and val, so it is a seen attack; `stolen_mandate_replay` runs on "
             "test accounts only.\n"))
    hh_ = dg["has_history_by_split_label"]
    w("Sessions without principal history, by split and label: " + ", ".join(
        f"{k.split('/')[0]} {k.split('/')[1]} {v}" for k, v in hh_.items() if k.endswith("has_history=0")) + ".\n")
    w("Recall at a fixed false-positive rate (threshold chosen on **val** legitimate sessions, then applied to test). "
      "The `raw` rows use the uncalibrated stage-2 probability, so the threshold is not pinned to the calibration "
      f"floor ({r['model'].get('risk_floor', 0.001)}); the `calibrated` rows use p_fraud, where a threshold equal to the floor just means "
      "'p_fraud above the floor'.\n")
    w("| Score | Target FPR | Threshold | Val FPR | Test recall | Test FPR | Unseen-config recall |")
    w("|---|---|---|---|---|---|---|")
    for rv in recs:
        w(f"| {rv['score']} | {_pct(rv['target_fpr'], 0)} | {rv['threshold']:.4g} | {_pct(rv['val_fpr'])} | "
          f"{_pct(rv['recall'])} | {_pct(rv['fpr'])} | {_pct(rv['unseen_config']['recall'])} |")
    w("")

    w("## Expected cost under the brief's matrix\n")
    w("Realised cost of each policy's actions on the test sessions (legitimate: allow ₹0, step-up ₹20, hold ₹150, "
      "block ₹500; fraudulent: 100% / 30% / 10% / 0% of the session's initiated amount).\n")
    w("| Slice | KYA / 1,000 | KYA, no hard rules / 1,000 | Rule policy / 1,000 | Allow-all / 1,000 | "
      "KYA vs rules | KYA vs allow-all |")
    w("|---|---|---|---|---|---|---|")
    for s in ("all_test", "seen_configs", "unseen_config", "unseen_frameworks", "unseen_attack_vs_legit",
              *attack_slices, "hard_mode", "standard", "assistive", "human_unusual_amount", *DATA_SLICES):
        if s not in K:
            continue
        k, mo, ru, al = (K[s]["cost"]["per_1000_sessions_inr"], MO[s]["cost"]["per_1000_sessions_inr"],
                         R[s]["cost"]["per_1000_sessions_inr"], A[s]["cost"]["per_1000_sessions_inr"])
        w(f"| {s} | {_inr(k)} | {_inr(mo)} | {_inr(ru)} | {_inr(al)} | {_lower(reduction(k, ru))} | "
          f"{_lower(reduction(k, al))} |")
    w("")
    w("| Policy (all test) | Total cost | Fraud loss | Friction on legitimate | Legit step-up | Legit any non-allow | "
      "Legit block | Fraud allowed | Actions allow/step_up/hold/block |")
    w("|---|---|---|---|---|---|---|---|---|")
    CO = r["policies"]["kya_cost_optimal_only"]
    for name, P in (("KYA", K), ("KYA, no hard rules", MO), ("KYA, pure cost argmin (no guards, no hard rules)", CO),
                    ("Rule policy", R), ("Allow-all", A)):
        c = P["all_test"]["cost"]
        ac_ = c["action_counts"]
        w(f"| {name} | {_inr(c['total_inr'])} | {_inr(c['fraud_loss_inr'])} | {_inr(c['friction_inr'])} | "
          f"{_pct(c['legit_step_up_rate'])} | {_pct(c['legit_non_allow_rate'])} | {_pct(c['legit_block_rate'])} | "
          f"{_pct(c['fraud_allow_rate'])} | {ac_['allow']}/{ac_['step_up']}/{ac_['hold']}/{ac_['block']} |")
    w("")
    w(f"Cost per 1,000 sessions at the test mix and re-weighted to a {_pct(PREVALENCE_SCENARIO, 0)} fraud scenario "
      "(all test). The scenario keeps each class's realised cost per session from this run, so it assumes the "
      "decisions on each class carry over to a mix with far fewer frauds; it is not a measured base rate.\n")
    w(f"| Policy | Test mix / 1,000 | {_pct(PREVALENCE_SCENARIO, 0)} fraud scenario / 1,000 |")
    w("|---|---|---|")
    for name, P in (("KYA", K), ("KYA, no hard rules", MO), ("Rule policy", R), ("Allow-all", A)):
        c = P["all_test"]["cost"]
        w(f"| {name} | {_inr(c['per_1000_sessions_inr'])} | {_inr(c[PREV_KEY])} |")
    kl = K["all_test"]["cost"]
    la_ = kl["legit_action_counts"]
    w(f"\nLegitimate test sessions (n={kl['legit_sessions']}): allow {la_['allow']}, step-up {la_['step_up']} "
      f"({_pct(kl['legit_step_up_rate'])}), hold {la_['hold']}, block {la_['block']}; not allowed "
      f"{kl['legit_sessions'] - la_['allow']} ({_pct(kl['legit_non_allow_rate'])}). Fraudulent sessions allowed: "
      f"{kl['fraud_allowed']} of {K['all_test']['fraud']['n_fraud']}, ₹{kl['fraud_allowed_inr']:,.0f} at stake.")
    share = ds["split_counts"]["test"]["fraud"] / ds["split_counts"]["test"]["sessions"]
    w(f"\nThe test split is {_pct(share)} fraudulent by design (see `docs/DATA.md`), far above any real base rate, so cost "
      "per 1,000 sessions is for this mix only. The rule policy blocks when `navigator.webdriver` is set and steps up "
      "a new payee above ₹10,000 (`kya/policy.py`). \"KYA, no hard rules\" is the model action after the two "
      "guards in `kya/policy.py` (the model alone never blocks below p_fraud 0.9; a session with p_fraud ≥ 0.9 and "
      f"nothing at stake is stepped up); guards changed {sum(dg['guards'].values())} test decisions "
      f"({', '.join(f'{k} {v}' for k, v in sorted(dg['guards'].items())) or 'none'}).\n")
    if "human_unusual_amount" in K:
        hu = K["human_unusual_amount"]["cost"]
        ac_ = hu["action_counts"]
        w(f"**Legitimate humans with an unusual amount** (largest amount z-score ≥ {UNUSUAL_AMOUNT_Z:g} against "
          f"their own history, n={hu['n']}): any non-allow {_pct(hu['legit_non_allow_rate'])}, step-up "
          f"{_pct(hu['legit_step_up_rate'])}, block {_pct(hu['legit_block_rate'])} "
          f"(allow/step_up/hold/block {ac_['allow']}/{ac_['step_up']}/{ac_['hold']}/{ac_['block']}). The generator "
          "gives about 8% of ordinary human transfers to saved payees 3 to 12 times the usual amount, so a high "
          "amount alone is not a fraud label.\n")

    L.extend(render_registry(r.get("registry")))
    a = r["assistive"]
    w("## Assistive-technology users (fairness slice)\n")
    w(f"Simulated screen-reader and switch-access users, all legitimate (n={a['n']}).\n")
    w("| Measure | KYA | Rule policy |")
    w("|---|---|---|")
    w(f"| Classified as non-human | {_pct(a['classified_non_human_rate'])} | n/a |")
    na = round(a['non_allow_rate'] * a['n']) if a['n'] else 0
    w(f"| False-positive rate (any action other than allow) | {_pct(a['non_allow_rate'])} ({na} of {a['n']}) | "
      f"{_pct(a['rule_policy_non_allow_rate'])} |")
    w(f"| Stepped up | {_pct(a['step_up_rate'])} | |")
    w(f"| Blocked | {_pct(a['block_rate'])} | |")
    w(f"| Mean trust score | {_f(a['mean_trust'], 1)} | |")
    w("")

    w("The accessibility-safe friction cap is off in this run (it failed one of its pre-registered criteria on "
      "development data; `report/DEV-SELECTION.md`), so these figures are the scorer without it.\n")

    ma = r.get("mandate_attacks") or {}
    if GAMING in ma:
        g = ma[GAMING]
        gs = K.get(f"unseen_attack_{GAMING}")
        L.extend(gaming_intro(g, GAMING in ds["holdout"]["scenarios"]))
        if gs:
            w(f"Against every legitimate test session: ROC-AUC {auc_cell(gs['fraud'], 'roc_auc')}, PR-AUC "
              f"{auc_cell(gs['fraud'], 'pr_auc')} (rule policy ROC-AUC {auc_cell(R[f'unseen_attack_{GAMING}']['fraud'], 'roc_auc')}). "
              f"{gaming_counts(g)}\n")
        else:
            w(f"{gaming_counts(g)}\n")
        nm = r.get("ablations", {}).get("no_mandate", {})
        if gs and f"unseen_attack_{GAMING}" in nm:
            ng = nm[f"unseen_attack_{GAMING}"]
            w(f"The `no_mandate` ablation scores ROC-AUC {auc_cell(ng['fraud'], 'roc_auc')} on this slice and allows "
              f"{ng['cost']['fraud_allowed']} gaming sessions, but without mandate signals it does not allow "
              f"{_pct(nm['all_test']['cost']['legit_non_allow_rate'])} of all legitimate test sessions (full KYA: "
              f"{_pct(K['all_test']['cost']['legit_non_allow_rate'])}). In the full scorer a valid mandate lowers the "
              "fraud estimate, and gaming agents inherit that trust; the five mandate-use features did not offset it "
              "for the first-payee and cap-probing tactics (mean p_fraud below).\n")
        w("| Tactic | n | Allowed | ₹ allowed / initiated | Actions allow/step_up/hold/block | Mean p_fraud |")
        w("|---|---|---|---|---|---|")
        for tac, v in g["by_tactic"].items():
            w(f"| {tac} | {v['n']} | {v['allowed']} | ₹{v['allowed_inr']:,.0f} / ₹{v['amount_inr']:,.0f} | "
              f"{'/'.join(str(v['actions'][x]) for x in policy.ACTIONS)} | {v['mean_p_fraud']:.3f} |")
        w("")
    if REPLAY in ma:
        rp = ma[REPLAY]
        w(f"**`{REPLAY}`** (n={rp['n']}) is reported apart from the model metrics because a deterministic check catches "
          f"it: the device-binding check fired on {rp['device_mismatch']} sessions and the revocation check on "
          f"{rp['revoked']}; {rp['floor_hold_or_block']} of {rp['n']} had a mandate rule floor of hold or block. Final "
          f"actions allow/step_up/hold/block: {'/'.join(str(rp['actions'][x]) for x in policy.ACTIONS)}; the model "
          f"alone, before the mandate rules: {'/'.join(str(rp['model_only_actions'][x]) for x in policy.ACTIONS)}. "
          "Device binding here is a hash of the server-side User-Agent, so a replay that copies the User-Agent would "
          "pass it.\n")

    L.extend(render_paid_twice(r.get("paid_twice_runs")))
    rc_ = r.get("receipts")
    cf_ = r.get("counterfactual")
    if rc_:
        w("## Decision receipts\n")
        ap_ = rc_["append"]
        w(f"Every test decision was appended to a signed, hash-chained receipt log (`kya/receipts.py`) in a temporary "
          f"directory: {rc_['entries']} entries, verified {'intact' if rc_['verified'] else 'NOT intact'} in "
          f"{rc_['verify_seconds']} s, about {rc_['bytes_per_entry']:,} bytes per entry. Building and appending one "
          f"receipt (input digest, Ed25519 signature, write) took p50 {ap_['p50_ms']:.3f} ms and p95 "
          f"{ap_['p95_ms']:.3f} ms; it runs after the decision, outside `latency_ms`. Tampering with copies:\n")
        w("| Change to the log | Detected |")
        w("|---|---|")
        for name, v in sorted(rc_["tamper"].items()):  # fixed order, so reruns differ only where numbers do
            w(f"| {name} | {'yes' if v['detected'] else 'no'} |")
        w("")
    if cf_:
        w(f"Analyst counterfactual: {cf_['with_amount_threshold']} of {cf_['decisions']} test decisions carry an "
          f"amount threshold; on {cf_['consistent']} of them the policy allows just below it and does not allow just "
          "above it with the same fraud estimate and mandate codes. The rest carry a mandate what-if or no reachable "
          "threshold. What set the action: " + ", ".join(f"{k} {v}" for k, v in sorted(cf_["chosen_by"].items()))
          + ".\n")

    pv = r.get("prev_scorer")
    if pv and pv.get("status") == "ok":
        o, n_ = pv["old"], pv["new"]
        w("## Earlier scorer on identical sessions\n")
        w(f"The simulator changed in this round, so cost and rates from earlier runs are on different sessions and "
          f"are not compared. This table uses only the {pv['n']} test sessions ({pv['n_fraud']} fraudulent) whose "
          f"events and account history are identical in both simulator versions ({pv['criteria']}). The earlier "
          f"scorer (commit {pv['commit']}, retrained there by `make prevscore`) was scored in its own checkout; its "
          "stored outputs are compared here. The sessions are mostly those without a mandate, so the table says "
          "little about the mandate changes.\n")
        w("| Measure (identical sessions) | Earlier scorer | This scorer |")
        w("|---|---|---|")
        w(f"| Class macro-F1 | {_f(o['class']['macro_f1'])} | {_f(n_['class']['macro_f1'])} |")
        w(f"| Cost per 1,000 sessions | {_inr(o['cost']['per_1000_sessions_inr'])} | "
          f"{_inr(n_['cost']['per_1000_sessions_inr'])} |")
        w(f"| Fraud allowed (₹ at stake) | {o['cost']['fraud_allowed']} (₹{o['cost']['fraud_allowed_inr']:,.0f}) | "
          f"{n_['cost']['fraud_allowed']} (₹{n_['cost']['fraud_allowed_inr']:,.0f}) |")
        for lab, key in (("Legitimate step-up / hold / block", None),):
            ol, nl = o["cost"]["legit_action_counts"], n_["cost"]["legit_action_counts"]
            w(f"| {lab} | {ol['step_up']} / {ol['hold']} / {ol['block']} | {nl['step_up']} / {nl['hold']} / "
              f"{nl['block']} |")
        w(f"| Same action / same class | {_pct(pv['action_agreement'])} / {_pct(pv['class_agreement'])} | |")
        if n_["class"]["macro_f1"] < o["class"]["macro_f1"]:
            w(f"\nClass macro-F1 is lower for this scorer on the same sessions ({_f(o['class']['macro_f1'])} → "
              f"{_f(n_['class']['macro_f1'])}): the stage-1 model retrained on the revised training data generalises "
              "worse to the held-out `computer_use` agents. This is a regression; its cause was not diagnosed, and it "
              "was found after the test run, so nothing was changed.")
        w("\nChanged decisions, legitimate: " + (", ".join(f"{k} {v}" for k, v in sorted(pv["legit_changes"].items()))
                                               or "none") + "; fraudulent: "
          + (", ".join(f"{k} {v}" for k, v in sorted(pv["fraud_changes"].items())) or "none") + ".\n")
    elif pv:
        w(f"Earlier-scorer comparison: {pv.get('status')} (`eval/prev_scorer_identical.json`); not reported.\n")

    lr = r["latency"]
    w("## Latency\n")
    w(f"Machine: {lr['machine']['platform']}, {lr['machine']['processor']}, {lr['machine']['cpu_count']} logical "
      f"CPUs, Python {lr['machine']['python']}.\n")
    w("| Path | Runs | p50 | p95 | p99 | max |")
    w("|---|---|---|---|---|---|")
    for label, v in (("score(): one full test session from scratch", lr["score_full_session"]),
                     ("IncrementalScorer.update(): one new event", lr["incremental_update"]),
                     ("POST /score via TestClient (validation + scoring + receipt + JSON, no network)",
                      lr["http_testclient_round_trip"])):
        w(f"| {label} | {v['runs']} | {v['p50_ms']:.3f} ms | {v['p95_ms']:.3f} ms | {v['p99_ms']:.3f} ms | "
          f"{v['max_ms']:.3f} ms |")
    la = lr.get("load_average_1_5_15", {})
    w(f"\nFull sessions average {lr['score_full_session']['events_per_session_mean']:.0f} events. "
      f"`latency_ms` in each response is measured inside score(). These are from this `{command}` run "
      f"({lr['score_full_session']['runs']} = every test session twice). `{benchmark}` runs every test session once "
      "and prints its own figures, which differ run to run. The machine was shared with other work: 1/5/15-minute "
      f"load average {la.get('before_latency') or 'not available on this OS'} before the latency step. Quote latency as a range across runs; "
      "every run so far is far under the 100 ms budget.\n")

    rs = r["reasons"]
    w("## Reason codes\n")
    w(f"- {rs['with_reasons']} of {rs['decisions']} test decisions ({_pct(rs['share'])}) carry at least one "
      f"non-empty reason; mean {rs['mean_reasons_per_decision']:.2f} reasons per decision.")
    w(f"- Re-scoring after every event on every 8th test session: {rs['incremental_with_reasons']} of "
      f"{rs['incremental_rescores']} responses ({_pct(rs['incremental_share'])}) carry reasons.")
    w(f"- Decisions with a reason that names a class at 50% or more other than `agent_class`: "
      f"{dg['reason_class_conflicts']} (reason text shows the calibrated class probabilities).\n")

    w("## Ablations\n")
    w("Each ablation retrains both stages on train with the features removed and recalibrates them as the full "
      "model is calibrated (never on test); all scored on the same test sessions.\n")
    w("| Variant | Features | Macro-F1 | ROC-AUC | PR-AUC | Cost / 1,000 | Legit non-allow | Unseen macro-F1 | "
      "Unseen ROC-AUC | Hard-mode macro-F1 |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    w(f"| full KYA | {r['model']['n_features']} | {_f(cls['macro_f1'])} | {auc_cell(K['all_test']['fraud'], 'roc_auc')} | "
      f"{auc_cell(K['all_test']['fraud'], 'pr_auc')} | {_inr(kc)} | {_pct(K['all_test']['cost']['legit_non_allow_rate'])} | "
      f"{_f(K['unseen_config']['class']['macro_f1'])} | {auc_cell(K['unseen_config']['fraud'], 'roc_auc')} | "
      f"{_f(K['hard_mode']['class']['macro_f1'])} |")
    for name, v in sorted(r["ablations"].items()):  # fixed order (an in-memory run finishes them in any order)
        a_, u_, h_ = v["all_test"], v["unseen_config"], v["hard_mode"]
        w(f"| {name} ({v['note']}) | {v['n_features']} | {_f(a_['class']['macro_f1'])} | {auc_cell(a_['fraud'], 'roc_auc')} | "
          f"{auc_cell(a_['fraud'], 'pr_auc')} | {_inr(a_['cost']['per_1000_sessions_inr'])} | "
          f"{_pct(a_['cost']['legit_non_allow_rate'])} | {_f(u_['class']['macro_f1'])} | "
          f"{auc_cell(u_['fraud'], 'roc_auc')} | {_f(h_['class']['macro_f1'])} |")
    w("")
    gk = f"unseen_attack_{GAMING}"
    if gk in K and all(gk in v for v in r["ablations"].values()):
        w(f"Ablations on the held-out `{GAMING}` slice (gaming sessions against every legitimate test session):\n")
        w("| Variant | ROC-AUC | PR-AUC | Gaming allowed | ₹ allowed | Cost / 1,000 on slice |")
        w("|---|---|---|---|---|---|")
        rows = [("full KYA", K[gk])] + [(n, v[gk]) for n, v in sorted(r["ablations"].items())]
        for name, v in rows:
            c = v["cost"]
            w(f"| {name} | {auc_cell(v['fraud'], 'roc_auc')} | {auc_cell(v['fraud'], 'pr_auc')} | {c['fraud_allowed']} of "
              f"{v['fraud']['n_fraud']} | ₹{c['fraud_allowed_inr']:,.0f} | {_inr(c['per_1000_sessions_inr'])} |")
        w("")
    ag = r["batch_vs_scoring_path"]
    w(f"Ablations use the batch prediction path. On the full model it agrees with the scoring path on "
      f"{_pct(ag['action_agreement'])} of actions and {_pct(ag['class_agreement'])} of classes (largest p_fraud "
      f"difference {ag['max_abs_p_fraud_diff']:.2e}).\n")

    imp = r.get("importance") or {}
    if imp:
        w("## What the models rely on\n")
        w("Mean absolute TreeSHAP contribution on the test sessions (log-odds units), top 10 per stage.\n")
        w("| Rank | Stage 1 (class) feature | mean abs SHAP | Stage 2 (fraud) feature | mean abs SHAP |")
        w("|---|---|---|---|---|")
        for i, (a_, b_) in enumerate(zip(imp["stage1_class"], imp["stage2_fraud"]), 1):
            w(f"| {i} | `{a_[0]}` | {a_[1]:.3f} | `{b_[0]}` | {b_[1]:.3f} |")
        w("")

    w("## Not attempted\n")
    w("| Item (from the abstract or brief) | Status |")
    w("|---|---|")
    for item, status in not_attempted_rows(r["dataset"].get("coverage"), _pct(PREVALENCE_SCENARIO, 0),
                                           r.get("settings")):
        w(f"| {item} | {status} |")
    w("")
    if r.get("rigour"):
        L = summary_intervals(L, r["rigour"])
        L.extend(["", render_rigour(r["rigour"])])
    return "\n".join(L) + "\n"


def summary_intervals(lines: list[str], rigour: dict) -> list[str]:
    """Add bootstrap intervals to the existing summary without rewriting unrelated tables."""
    specs = [
        ("Macro-F1, human", "all", ("macro_f1",)),
        ("Per-class recall", "all", tuple(f"recall_{c}" for c in CLASSES)),
        ("Macro-F1, hard", "hard_mode", ("macro_f1",)),
        ("ROC-AUC, fraudulent", "all", ("roc_auc",)),
        ("PR-AUC, fraudulent", "all", ("pr_auc",)),
        ("Fraudulent sessions not allowed", "all", ("fraud_not_allowed_rate",)),
        ("ROC-AUC / PR-AUC on", "unseen_config", ("roc_auc", "pr_auc")),
        ("Expected cost per 1,000 sessions, re-weighted", "all", ("scenario_cost_per_1000",)),
        ("Expected cost per 1,000 sessions", "all", ("cost_per_1000",)),
    ]
    out, active = [], False
    for line in lines:
        if line.startswith("## Results summary table"):
            active = True
        elif active and line.startswith("###"):
            active = False
        if active and line.startswith("|"):
            if line.startswith("| Metric"):
                cell = "95% account-bootstrap interval"
            elif line.startswith("|---"):
                cell = "---"
            else:
                cell = "not bootstrapped (timing / coverage)"
                for prefix, view, keys in specs:
                    if line.startswith("| " + prefix):
                        ci = rigour["bootstrap"].get(view, {}).get("intervals", {})
                        draws = rigour["bootstrap"].get(view, {}).get("draws")
                        cell = " / ".join(interval_cell(ci.get(k), draws) for k in keys)
                        break
            line += " " + cell + " |"
        out.append(line)
        if active and line.startswith("## Results summary table"):
            b = rigour["bootstrap"].get("all", {})
            out.extend(["", f"Whole-account bootstrap: {b.get('draws', 1000):,} draws, seed {b.get('seed', 2026)}, "
                        f"{b.get('n_accounts', 'an unrecorded number of')} test accounts, percentile 95% intervals. "
                        "Repeated accounts retain all sessions. n is the number of finite draws out of the draws made; "
                        "an interval with no finite draw is undefined. Intervals condition on the fitted model. Rates "
                        "use fractions; costs use INR per 1,000."])
    # Include the friction target explicitly in the same summary table.
    idx = next(i for i, v in enumerate(out) if v.startswith("| p50 / p95"))
    ci = rigour["bootstrap"]["all"]["intervals"]
    for label, key in (("Legitimate step-up rate", "legit_step_up_rate"),
                       ("Legitimate holds + blocks per 1,000 sessions", "legit_hold_block_per_1000")):
        c = ci[key]
        value = "undefined" if c['estimate'] is None else f"{c['estimate']:.6g}"
        interval = interval_cell(c, rigour["bootstrap"]["all"].get("draws"))
        out.insert(idx, f"| {label} | {value} | all test | — | {interval} |")
        idx += 1
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m eval")
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--model", type=Path, default=MODEL_PATH)
    ap.add_argument("--out-json", type=Path, default=RESULTS_JSON)
    ap.add_argument("--out-md", type=Path, default=RESULTS_MD)
    ap.add_argument("--samples", type=Path, default=SAMPLES_JSON, help="dashboard JSON path or 'none' to skip")
    ap.add_argument("--render-only", action="store_true",
                    help="rewrite --out-md from --out-json without scoring anything")
    args = ap.parse_args(argv)
    if args.render_only:
        if args.out_json.resolve() != RESULTS_JSON.resolve() and args.out_md.resolve() == RESULTS_MD.resolve():
            ap.error("set a separate --out-md when rendering another results file")
        results = json.loads(args.out_json.read_text(encoding="utf-8"))
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(results, args.out_json), encoding="utf-8")
        log(f"rewrote {args.out_md} from {args.out_json}")
        return
    # run() can fit and save a model on a cache miss. Protect that path as well as the reports.
    if args.data.resolve() != DATA_DIR.resolve() or args.model.resolve() != MODEL_PATH.resolve():
        if args.data.resolve() != DATA_DIR.resolve() and args.model.resolve() == MODEL_PATH.resolve():
            ap.error("set a separate --model for a different dataset")
        if (args.out_json.resolve() == RESULTS_JSON.resolve() or args.out_md.resolve() == RESULTS_MD.resolve()
                or args.samples.resolve() == SAMPLES_JSON.resolve()):
            ap.error("set separate --out-json, --out-md and --samples paths (or --samples none)")
    run(data_dir=args.data, model_path=args.model, out_json=args.out_json, out_md=args.out_md,
        samples_path=None if args.samples == Path("none") else args.samples)


if __name__ == "__main__":
    main()

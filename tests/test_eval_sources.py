"""eval.run end to end on fixture data with each combination of data sources present or absent (remediation F12):
the JSON and the Markdown must agree with each other and with the sessions actually evaluated. Fixture data only
(tests/kya_fixtures.py); its "test" split is not the finals hold-out."""
from __future__ import annotations

import copy
import json
import re
import shutil
from pathlib import Path

import pytest

from eval import run as er
from kya.model import data_fingerprint
from kya_fixtures import small_data, small_model

REAL_FW = "browser_use_live"


def _rewrite(d: Path, *, consented: int, real: int, unrecognised: int, rename_real: bool) -> dict:
    """Relabel the source of some test sessions (and one train human) in place; returns the test counts set."""
    split = json.loads((d / "split.json").read_text())
    test = set(split["sessions"]["test"])
    train = set(split["sessions"]["train"])
    lines = (d / "sessions.jsonl").read_text().splitlines()
    want = {"consented_humans": consented, "real_agents": real, "unrecognised_source": unrecognised}
    done = {k: 0 for k in want}
    train_consented = 0
    out = []
    for line in lines:
        obj = json.loads(line)
        m = obj["meta"]
        sid, human = m["session_id"], m["agent_class"] == "human"
        if sid in test and human and not m["is_fraud"] and done["consented_humans"] < consented:
            m["source"] = "consented_human"
            done["consented_humans"] += 1
        elif sid in test and not human and done["real_agents"] < real and (done["real_agents"] % 2 == m["is_fraud"]):
            m["source"] = "real_agent"  # alternate legit and fraud so the slice has both labels
            if rename_real:
                m["framework"] = REAL_FW
            done["real_agents"] += 1
        elif sid in test and not human and done["unrecognised_source"] < unrecognised:
            m.pop("source", None)
            done["unrecognised_source"] += 1
        elif sid in train and human and consented and not train_consented:
            m["source"] = "consented_human"
            train_consented = 1
        out.append(json.dumps(obj))
    assert done == want, done
    (d / "sessions.jsonl").write_text("\n".join(out) + "\n")
    return done


COMBOS = {
    "none": dict(consented=0, real=0, unrecognised=0, rename_real=False),
    "consented": dict(consented=5, real=0, unrecognised=0, rename_real=False),
    "real": dict(consented=0, real=6, unrecognised=0, rename_real=False),
    "all": dict(consented=4, real=6, unrecognised=2, rename_real=True),
}


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    """One eval.run per combination, reusing the fixture model (source and framework labels are not features)."""
    out = {}
    for name, combo in COMBOS.items():
        root = tmp_path_factory.mktemp(f"src-{name}")
        d = root / "data"
        shutil.copytree(small_data(), d)
        counts = _rewrite(d, **combo)
        model = copy.copy(small_model())
        model.info = dict(model.info, data_fingerprint=data_fingerprint(d))
        model.save(root / "m.joblib")
        res = er.run(data_dir=d, model_path=root / "m.joblib", out_json=root / "r.json", out_md=root / "R.md",
                     samples_path=root / "s.json", ablations={}, latency_repeats=1)
        out[name] = (counts, res, json.loads((root / "r.json").read_text()), (root / "R.md").read_text())
    return out


def _row(md: str, label: str) -> str | None:
    rows = [ln for ln in md.splitlines() if ln.startswith(f"| {label} |")]
    return rows[0] if rows else None


@pytest.mark.parametrize("name", list(COMBOS))
def test_json_counts_and_slices_match_the_data(evaluated, name):
    counts, res, data, md = evaluated[name]
    src = data["dataset"]["coverage"]["sources"]["test"]
    for k, v in counts.items():
        assert src[k] == v
    kya = data["policies"]["kya"]
    for k in ("consented_humans", "real_agents", "unrecognised_source"):
        assert (k in kya) == bool(counts[k]), k
        if counts[k]:
            assert kya[k]["class"]["n"] == counts[k] == data["dataset"]["test_slice_sizes"][k]
    total = sum(src.values())
    assert total == data["dataset"]["split_counts"]["test"]["sessions"] == kya["all_test"]["class"]["n"]
    assert data["dataset"]["coverage"]["real_agent_test"] == counts["real_agents"]
    assert data["settings"] == {"accessible_friction": False}


@pytest.mark.parametrize("name", list(COMBOS))
def test_markdown_states_what_the_json_holds(evaluated, name):
    counts, res, data, md = evaluated[name]
    src = data["dataset"]["coverage"]["sources"]
    # data sources table: one row per source with the JSON's counts; the unrecognised row only when there are any
    for g in er.SOURCE_SLICES:
        row = _row(md, er.SOURCE_TEXT[g])
        if g == "unrecognised_source" and not any(src[s][g] for s in src):
            assert row is None
            continue
        assert row == f"| {er.SOURCE_TEXT[g]} | {src['train'][g]} | {src['val'][g]} | {src['test'][g]} |"
    assert ("unrecognised or missing `source`**" in md) == bool(counts["unrecognised_source"])
    # the opening sentence
    if name == "none":
        assert "**All sessions are synthetic**" in md and "Test sessions by source" not in md
    else:
        assert "**All sessions are synthetic**" not in md
        assert "**Test sessions by source**" in md
        if counts["consented_humans"]:
            assert f"{counts['consented_humans']} consented human recordings" in md
        if counts["real_agents"]:
            assert f"{counts['real_agents']} real agent runs" in md
    # "Not attempted" rows follow the data
    na = md.split("## Not attempted", 1)[1]
    assert ("| Real or consented human sessions |" in na) == (not counts["consented_humans"])
    assert ("| Real browser-automation" in na) == (not counts["real_agents"])
    assert "built, off in this run (`ACCESSIBLE_FRICTION` false)" in na
    assert "it failed a pre-registered criterion" not in na
    # bootstrap draw counts come from the run
    b = data["rigour"]["bootstrap"]["all"]
    assert f"Whole-account bootstrap: {b['draws']:,} draws, seed {b['seed']}, {b['n_accounts']} test accounts" in md
    assert re.search(rf"\(n=\d+ of {b['draws']:,}\)", md)


def test_single_label_slices_render_as_undefined(evaluated):
    _, _, data, md = evaluated["consented"]
    f = data["policies"]["kya"]["consented_humans"]["fraud"]
    assert f["n_fraud"] == 0 and f["roc_auc"] is None
    fraud_rows = [ln for ln in md.split("## Fraud", 1)[1].splitlines() if ln.startswith("| consented_humans |")]
    assert fraud_rows and "| undefined (no fraudulent sessions) | undefined (no fraudulent sessions) |" in fraud_rows[0]
    _, _, data, md = evaluated["real"]
    f = data["policies"]["kya"]["real_agents"]["fraud"]
    assert f["n_fraud"] == 3 and f["roc_auc"] is not None  # both labels present: a number, not a status


def test_framework_manifest_is_checked_against_training_provenance(evaluated):
    for name in ("none", "consented", "real"):
        mf = evaluated[name][2]["dataset"]["coverage"]["framework_manifest"]
        assert mf["consistent"] and mf["declared"] == mf["absent_from_training"]
        assert "The two agree." in evaluated[name][3]
    _, _, data, md = evaluated["all"]
    mf = data["dataset"]["coverage"]["framework_manifest"]
    assert not mf["consistent"] and mf["absent_but_undeclared"] == [REAL_FW]
    assert f"**They disagree**: absent from training but not declared: `{REAL_FW}`" in md
    assert "the framework manifest does not match the data (see Data sources)" in md
    assert "frameworks_absent_from_training" in data["policies"]["kya"]


def test_older_results_files_keep_their_wording(evaluated):
    """A results file without per-source counts renders with the sentences it was written with."""
    _, _, data, _ = evaluated["none"]
    old = copy.deepcopy(data)
    for k in ("sources", "framework_manifest"):
        old["dataset"]["coverage"].pop(k)
    old.pop("settings")
    md = er.render_markdown(old)
    assert "**All sessions are synthetic**" in md and "## Data sources" not in md
    assert "built, off: it failed a pre-registered criterion on development data" in md

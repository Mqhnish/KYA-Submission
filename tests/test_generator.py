"""Generator: schema validity, labels, determinism and the split by account AND framework."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from generator.dataset import Context, build_split, dumps, generate, write_dataset
from generator.humans.ingest import load_recorded
from generator.scenarios import HOLDOUT_FRAMEWORKS, HOLDOUT_SCENARIOS
from kya.schema import AGENT_CLASSES, Session
from kya_fixtures import FIXTURE_SEED

ROOT = Path(__file__).resolve().parent.parent
SCALE = 0.1


@pytest.fixture(scope="module")
def sessions():
    return list(generate(FIXTURE_SEED, SCALE, validate=False))


@pytest.fixture(scope="module")
def split(sessions):
    return build_split(Context(FIXTURE_SEED), [s["meta"] for s in sessions])


def test_every_session_matches_the_schema(sessions):
    for s in sessions:
        sess = Session.model_validate({"events": s["events"]})
        assert sess.session_id == s["meta"]["session_id"]
        assert sess.account_id == s["meta"]["account_id"]


def test_meta_labels(sessions):
    for s in sessions:
        m = s["meta"]
        assert m["agent_class"] in AGENT_CLASSES
        assert m["label"] == ("fraudulent" if m["is_fraud"] else "legitimate")
        assert m["source"] == {"human": "simulated_human", "scripted_bot": "synthetic_bot",
                               "llm_agent": "synthetic_agent"}[m["agent_class"]]
        txns = [e for e in s["events"] if e["type"] == "txn_initiate"]
        assert m["txn_count"] == len(txns)
        assert m["amount_inr"] == pytest.approx(sum(e["amount_inr"] for e in txns))
        assert m["n_events"] == len(s["events"])


def test_class_is_not_fraud(sessions):
    """Fraud appears in every class and every class has legitimate sessions."""
    c = Counter((s["meta"]["agent_class"], s["meta"]["is_fraud"]) for s in sessions)
    for cls in AGENT_CLASSES:
        assert c[(cls, True)] > 0 and c[(cls, False)] > 0, cls
    human_fraud = {s["meta"]["scenario"] for s in sessions if s["meta"]["agent_class"] == "human"
                   and s["meta"]["is_fraud"]}
    assert human_fraud == {"ato_human", "app_scam"}


def test_assistive_humans_are_legitimate_humans(sessions):
    assistive = [s["meta"] for s in sessions if s["meta"]["assistive"]]
    assert assistive
    assert all(m["agent_class"] == "human" and not m["is_fraud"] for m in assistive)


def test_hard_mode_present_for_bots_and_agents(sessions):
    hard = Counter(s["meta"]["agent_class"] for s in sessions if s["meta"]["hard_mode"])
    assert hard["scripted_bot"] > 0 and hard["llm_agent"] > 0 and hard["human"] == 0


def test_deterministic_and_seed_sensitive(sessions):
    again = list(generate(FIXTURE_SEED, SCALE, validate=False))
    assert [dumps(s) for s in again] == [dumps(s) for s in sessions]
    other = list(generate(FIXTURE_SEED + 1, SCALE, validate=False))
    assert [dumps(s) for s in other] != [dumps(s) for s in sessions]


def test_write_dataset_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    write_dataset(a, seed=FIXTURE_SEED, scale=0.03)
    write_dataset(b, seed=FIXTURE_SEED, scale=0.03)
    for name in ("sessions.jsonl", "split.json", "history.json"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_split_accounts_disjoint(split):
    acc = {k: set(v) for k, v in split["accounts"].items()}
    assert not (acc["train"] & acc["val"]) and not (acc["train"] & acc["test"]) and not (acc["val"] & acc["test"])


def test_split_holds_out_frameworks_and_attack(sessions, split):
    of = {sid: name for name, ids in split["sessions"].items() for sid in ids}
    assert len(of) == len(sessions)
    by_split = {"train": set(), "val": set(), "test": set()}
    scen = {"train": set(), "val": set(), "test": set()}
    acc_of = {"train": set(), "val": set(), "test": set()}
    for s in sessions:
        m = s["meta"]
        k = of[m["session_id"]]
        by_split[k].add(m["framework"])
        scen[k].add(m["scenario"])
        acc_of[k].add(m["account_id"])
    seen = by_split["train"] | by_split["val"]
    for fw in HOLDOUT_FRAMEWORKS:
        assert fw in by_split["test"] and fw not in seen
    for sc in HOLDOUT_SCENARIOS:
        assert sc in scen["test"] and sc not in scen["train"] | scen["val"]
    assert "selenium" in HOLDOUT_FRAMEWORKS and "computer_use" in HOLDOUT_FRAMEWORKS  # one bot, one LLM agent
    assert not (acc_of["test"] & acc_of["train"])


def test_full_size_meets_brief():
    """The full plan (scale 1.0) meets the brief and the team's minimums."""
    from generator.dataset import session_specs

    specs = session_specs(1.0)
    assert len(specs) >= 1200
    assert sum(1 for _fw, _v, cls in specs if cls == "human") >= 60


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.root_artifacts
@pytest.mark.holdout  # regenerates every split, the held-out test sessions included
def test_data_dir_is_current():
    """data/ matches what the generator produces now (so `make data` is byte-identical)."""
    split = json.loads((ROOT / "data" / "split.json").read_text())
    h = hashlib.sha256()
    for s in generate(split["seed"], 1.0, validate=False):
        h.update((dumps(s) + "\n").encode("utf-8"))
    for s in load_recorded(ROOT / "data" / "recorded")[0]:  # consented recordings, appended by make data
        h.update((dumps(s) + "\n").encode("utf-8"))
    assert h.hexdigest() == _file_sha(ROOT / "data" / "sessions.jsonl")

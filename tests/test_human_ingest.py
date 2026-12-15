import json

import pytest

from generator.dataset import Context, write_dataset
from generator.humans import assign
from generator.humans.ingest import dataset_account, ingest, load_recorded, main, write
from test_human_validate import session

SEED = 900_111  # a fixture seed (tests/kya_fixtures.py FIXTURE_SEEDS), never the production or finals test seed


def _log(tmp_path, sessions):
    p = tmp_path / "live.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for s in sessions for e in s), encoding="utf-8")
    return p


def _recordings(tmp_path):
    good = [session(20, sid=f"a{i}", participant="P07", task=f"T{i}") for i in (1, 2)]
    other = session(20, sid="b1", participant="P12", task="T1")
    moved = [session(20, sid="c1", participant="P20"), session(20, sid="c2", participant="P20")]
    for e in moved[1]:
        e["account_id"] = "ACC0021"  # a participant must keep one mock account
    bad = session(20, sid="d1", participant=None)  # no participant code: not a consented recording
    return _log(tmp_path, good + [other] + moved + [bad])


def test_account_ids_are_per_participant():
    assert dataset_account("P07") == "HUM007" and dataset_account("P107") == "HUM107"
    with pytest.raises(ValueError):
        dataset_account("Mohnish")


def test_ingest_relabels_and_skips_what_it_must(tmp_path):
    sessions, participants, problems = ingest([_recordings(tmp_path)], assistive={"P12": "screen_reader"})
    assert set(participants) == {"P07", "P12"}
    assert any("P20 skipped" in p for p in problems) and any("d1" in p for p in problems)
    assert participants["P07"] == {"account_id": "HUM007", "mock_account": "ACC0007", "assistive_tech": None,
                                   "sessions": 2}
    for s in sessions:
        m = s["meta"]
        assert m["source"] == "consented_human" and m["agent_class"] == "human" and not m["is_fraud"]
        assert {e["account_id"] for e in s["events"]} == {m["account_id"]} != {"ACC0007"}
        assert [e["ts_ms"] for e in s["events"]] == sorted(e["ts_ms"] for e in s["events"])
        assert m["amount_inr"] == 500.0 and m["txn_count"] == 1
    p12 = next(s for s in sessions if s["meta"]["participant"] == "P12")["meta"]
    assert p12["assistive"] and p12["variant"] == "assistive" and p12["assistive_tech"] == "screen_reader"
    sessions, participants, _ = ingest([_recordings(tmp_path)], exclude=["P07"])
    assert set(participants) == {"P12"}


def test_cli_writes_what_make_data_reads(tmp_path):
    out = tmp_path / "recorded"
    assert main([str(_recordings(tmp_path)), "--out", str(out), "--assistive", "P12=switch_access"]) == 0
    sessions, participants = load_recorded(out)
    assert len(sessions) == 3 and participants["P12"]["assistive_tech"] == "switch_access"
    with pytest.raises(SystemExit):
        main([str(_recordings(tmp_path)), "--out", str(out), "--assistive", "P12=Asha"])
    assert load_recorded(tmp_path / "nothing") == ([], {})


def test_make_data_appends_recordings_with_history_and_split(tmp_path):
    sessions, participants, _ = ingest([_recordings(tmp_path)])
    write(tmp_path / "data" / "recorded", sessions, participants)
    persisted = tmp_path / "assignments.json"
    with pytest.raises(ValueError, match="no persisted split for P07, P12"):
        write_dataset(tmp_path / "data", SEED, scale=0.02, validate=False, assignments_path=persisted)
    assert not (tmp_path / "data" / "sessions.jsonl").exists()
    assign.save(persisted, assign.assign({}, ["P07"], train_only=["P12"], seed=SEED))
    write_dataset(tmp_path / "data", SEED, scale=0.02, validate=False, assignments_path=persisted)
    split = json.loads((tmp_path / "data" / "split.json").read_text())
    history = json.loads((tmp_path / "data" / "history.json").read_text())
    lines = [json.loads(x) for x in (tmp_path / "data" / "sessions.jsonl").read_text().splitlines()]
    recorded = [x for x in lines if x["meta"]["source"] == "consented_human"]
    assert len(recorded) == 3 and lines[-3:] == recorded
    assert split["recorded_participants"] == {"P07": "train", "P12": "train"}  # 1 shuffled person: train
    for code, name in split["recorded_participants"].items():
        acc = participants[code]["account_id"]
        assert acc in split["accounts"][name]
        assert all(sid in split["sessions"][name] for sid in (s["meta"]["session_id"] for s in recorded
                                                                if s["meta"]["participant"] == code))
    sim = Context(SEED).accounts["ACC0007"]
    assert history["HUM007"]["transactions"] == sim["history"]
    assert history["HUM007"]["saved_payees"] == sim["payees"]
    assert history["HUM007"]["known_devices"] == [] and history["HUM007"]["mandates"] == {}


def test_without_recordings_split_is_unchanged(tmp_path):
    write_dataset(tmp_path, SEED, scale=0.02, validate=False, assignments_path=tmp_path / "none.json")
    assert "recorded_participants" not in json.loads((tmp_path / "split.json").read_text())

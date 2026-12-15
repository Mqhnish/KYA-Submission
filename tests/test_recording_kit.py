import json
from datetime import datetime

import pytest

from generator.humans import assign, kit
from tests.test_human_validate import session


def test_account_matches_code_and_rejects_out_of_range():
    assert kit.account_for("P07") == "ACC0007"
    assert kit.account_for("P100") == "ACC0100"
    with pytest.raises(ValueError):
        kit.account_for("P101")  # ACC0101 onwards is for the demo and agent runs


def test_codes_include_team_and_refuse_overlap():
    cs = kit.codes(3)
    assert cs == ["P01", "P02", "P03", "P91", "P92", "P93", "P94"]
    assert kit.codes(32, first=31)[:2] == ["P31", "P32"]
    with pytest.raises(ValueError):
        kit.codes(91)
    with pytest.raises(ValueError):
        kit.codes(30, first=31)


def test_card_details_are_stable_and_affordable():
    a, b = kit.card_details("P07"), kit.card_details("P07")
    assert a == b
    assert a["account"] == "ACC0007" and a["saved_payee"] in ("PAY0007A", "PAY0007B")
    for code in kit.codes(90):
        d = kit.card_details(code)
        assert d["t2_amount"] + d["t3_amount"] + d["t4_amount"] < 26_750  # smallest starting balance


def test_build_writes_pack_with_codes_and_no_names(tmp_path):
    files = kit.build(tmp_path, 2, "Runner Name, runner@example.org")
    assert sorted(p.name for p in files) == ["consent-forms.html", "register.html", "runner.html", "task-cards.html"]
    forms = (tmp_path / "consent-forms.html").read_text(encoding="utf-8")
    assert forms.count('class="code"') == 6 and "<b>P02</b>" in forms
    assert "Runner Name" in forms and "Status:" not in forms and "Keep signed forms" not in forms
    cards = (tmp_path / "task-cards.html").read_text(encoding="utf-8")
    assert "ACC0091" in cards and "team member" in cards


def test_close_day_assigns_new_codes_and_moves_log(tmp_path):
    log = tmp_path / "live.jsonl"
    rows = session(20, sid="a", participant="P07", task="T1") + session(20, sid="b", participant="P91", task="T2")
    rows += session(2, sid="c", participant=None)  # no code: must be re-recorded
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    afile = tmp_path / "assignments.json"
    rc = kit.close_day(log, tmp_path / "raw", afile, now=datetime(2026, 12, 9, 18, 30), seed=7)
    assert rc == 1
    assert not log.exists() and (tmp_path / "raw" / "2026-12-09-1830.jsonl").exists()
    got = assign.load(afile)
    assert set(got) == {"P07", "P91"} and got["P91"]["how"] == "train_only"
    split = got["P07"]["split"]
    log.write_text("".join(json.dumps(r) + "\n" for r in session(20, sid="d", participant="P07")), encoding="utf-8")
    assert kit.close_day(log, tmp_path / "raw", afile, now=datetime(2026, 12, 9, 18, 30), seed=7) == 0
    assert assign.load(afile)["P07"]["split"] == split  # a code's split never moves
    assert (tmp_path / "raw" / "2026-12-09-1830-1.jsonl").exists()


def test_close_day_without_log(tmp_path):
    assert kit.close_day(tmp_path / "none.jsonl", tmp_path / "raw", tmp_path / "a.json", seed=7) == 0

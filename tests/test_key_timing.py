"""Opt-in per-key timing: pairing in the logger, the schema field, and that no decision or stream reads it."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from kya.features import extract
from kya.receipts import InputDigest
from kya.schema import Event, Session, sort_events
from mockbank.app import create_app

ROOT = Path(__file__).resolve().parent.parent


def typed(flag):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    out = subprocess.run([node, str(ROOT / "tests/key_timing_harness.js"), str(ROOT / "mockbank/static/logger.js"), flag],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    return [json.loads(x) for x in out.splitlines()]


def plain(events):
    """Events without what differs between two runs of the harness."""
    return [{k: v for k, v in e.items() if k not in ("key_timing", "event_id", "ts_ms", "key_interval_ms")}
            for e in events]


def test_each_release_is_paired_with_its_own_press():
    totals = [(e["type"], e["key_timing"]) for e in typed("1") if "key_timing" in e]
    assert totals == [("blur", {"presses": 3, "hold_mean_ms": 100, "overlaps": 1}),
                      ("form_submit", {"presses": 1, "hold_mean_ms": 50, "overlaps": 0})]


def test_off_by_default_and_the_other_events_are_unchanged():
    off, on = typed(""), typed("1")
    assert not any("key_timing" in e for e in off)
    assert plain(off) == plain(on)


def test_no_key_code_leaves_the_page():
    text = json.dumps(typed("1"))
    assert "KeyQ" not in text and "ShiftLeft" not in text
    assert not {"code", "key"} & {k for e in typed("1") for k in e}


def test_bank_asks_for_totals_only_when_told_to(tmp_path, monkeypatch):
    monkeypatch.delenv("KYA_KEY_TIMING", raising=False)
    before = TestClient(create_app(tmp_path / "a.jsonl")).get("/transfer").text
    assert "data-key-timing" not in before
    monkeypatch.setenv("KYA_KEY_TIMING", "1")
    after = TestClient(create_app(tmp_path / "b.jsonl")).get("/transfer").text
    assert after.replace(' data-key-timing="1"', "", 1) == before and after != before


def test_bank_logs_the_totals(tmp_path):
    log = tmp_path / "live.jsonl"
    bank = TestClient(create_app(log))
    events = typed("1")
    sid = events[0]["session_id"]
    assert bank.post("/api/login", json={"account_id": "ACC0001", "password": "demo", "session_id": sid}).status_code == 200
    assert bank.post("/events", json=events).json()["rejected"] == []
    logged = [json.loads(x) for x in log.read_text().splitlines()]
    assert [e["key_timing"] for e in logged if e.get("key_timing")] == [e["key_timing"] for e in events if "key_timing" in e]


def test_schema_limits_where_and_what():
    base = dict(session_id="s", account_id="a", ts_ms=0, page="transfer")
    good = {"presses": 2, "hold_mean_ms": 90, "overlaps": 1}
    Event(**base, type="blur", key_timing=good)
    for typ, timing in (("click", good), ("blur", {**good, "overlaps": 3}), ("blur", {**good, "presses": 0}),
                        ("blur", {**good, "keys": ["a"]})):
        with pytest.raises(ValidationError):
            Event(**base, type=typ, key_timing=timing)


def test_features_ignore_the_totals_in_replay_and_stream():
    events = sort_events([Event(**e) for e in typed("1")])
    Session(events=events)
    without = [e.model_copy(update={"key_timing": None}) for e in events]
    for i in range(1, len(events) + 1):
        assert extract(events[:i]) == extract(without[:i])


def test_receipt_digest_covers_the_totals_and_older_events_keep_theirs():
    events = [Event(**e) for e in typed("1")]
    stream = InputDigest()
    for e in events:
        stream.add(e)
    without = [e.model_copy(update={"key_timing": None}) for e in events]
    assert InputDigest(events).hexdigest() == stream.hexdigest() != InputDigest(without).hexdigest()
    assert InputDigest(without).hexdigest() == InputDigest(
        [{k: v for k, v in e.items() if k != "key_timing"} for e in (x.model_dump(exclude_none=True) for x in events)]
    ).hexdigest()

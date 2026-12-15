"""Live path hardening (F08-F10, F13), with independent fixtures only (tests/kya_fixtures.py, seeds 900_000+).

F08 event identity, order and retries: event_id and seq on live events; repeats dropped; late events re-sorted.
F09 client telemetry kept apart from bank events: POST /events takes only UI events from a logged-in session.
F10 delivery acknowledgements: the bank acks by event_id; the browser logger resends until acked.
F13 revision-based live caching: /live/score is cached and labelled by the log's revision for the session, and the
    dashboard shows the score that belongs to the events it shows.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

from kya_fixtures import sessions, small_model

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    from fastapi.testclient import TestClient

from kya.api import create_app
from kya.live import LiveLog
from kya.schema import BANK_ONLY_FIELDS, Event, Session, dedupe_events, sort_events
from mockbank.app import create_app as create_bank

ROOT = Path(__file__).resolve().parent.parent
ANALYST = {"X-KYA-Role": "analyst"}
SAME = ("agent_class", "trust_score", "action", "reasons")


@pytest.fixture(scope="module")
def session():
    """A fixture session with a payment, each event given an id and seq as the live path does."""
    meta, events = next((m, e) for m, e in sessions("train") if m["txn_count"] >= 1 and len(e) >= 40)
    sid = meta["session_id"]
    return meta, [{**e, "event_id": f"{sid}-e{i}", "seq": i} for i, e in enumerate(events)]


def _write(path: Path, events, mode="a"):
    with open(path, mode, encoding="utf-8") as fh:
        for ev in events:
            fh.write(json.dumps(ev) + "\n")


def _late(events, i=0):
    """A client scroll event that sorts before every event in the session."""
    first = events[0]
    return {"session_id": first["session_id"], "account_id": first["account_id"], "ts_ms": first["ts_ms"] - 1,
            "type": "scroll", "page": first["page"], "target": "window", "source": "client",
            "event_id": f"{first['session_id']}-late{i}", "seq": 10_000 + i}


def _receipt_lines(path: Path) -> int:
    return sum(1 for x in path.read_text(encoding="utf-8").splitlines() if x.strip()) if path.exists() else 0


# ---------------------------------------------------------------- F08: identity and order
def test_sort_breaks_same_ms_ties_by_seq_and_keeps_old_order_without_it():
    base = {"session_id": "s", "account_id": "A", "type": "click", "page": "p"}
    a, b, c = (Event(**base, ts_ms=5, seq=2, target="a"), Event(**base, ts_ms=5, seq=1, target="b"),
               Event(**base, ts_ms=4, target="c"))
    assert [e.target for e in sort_events([a, b, c])] == ["c", "b", "a"]
    x, y = Event(**base, ts_ms=5, target="x"), Event(**base, ts_ms=5, target="y")
    assert [e.target for e in sort_events([y, x])] == ["y", "x"]  # generated data: stable, as before


def test_dedupe_keeps_the_first_of_each_event_id_and_every_event_without_one():
    base = {"session_id": "s", "account_id": "A", "type": "click", "page": "p", "ts_ms": 1}
    evs = [Event(**base, event_id="1", target="first"), Event(**base, event_id="1", target="again"),
           Event(**base, target="n1"), Event(**base, target="n2")]
    assert [e.target for e in dedupe_events(evs)] == ["first", "n1", "n2"]


def test_live_log_drops_repeats_and_forged_bank_events_and_counts_revisions(tmp_path, session):
    _, events = session
    log = tmp_path / "live.jsonl"
    half = len(events) // 2
    _write(log, list(reversed(events[:half])), mode="w")
    live = LiveLog(log)
    sid = events[0]["session_id"]
    r1, got = live.snapshot(sid)
    assert len(got) == half and [e.ts_ms for e in got] == sorted(e["ts_ms"] for e in events[:half])
    assert live.snapshot(sid)[0] == r1  # nothing new, same revision

    _write(log, events[:5])  # a resent batch
    assert live.snapshot(sid) == (r1, got) and live.duplicates == 5

    txn = next(e for e in events if e["type"] == "txn_initiate")
    forged = {**txn, "source": "client", "event_id": "forged-1", "amount_inr": 1.0}
    _write(log, [forged, {**forged, "event_id": "forged-2", "source": None}])
    assert live.snapshot(sid)[0] == r1 and live.rejected == 2  # a client line cannot claim a payment

    _write(log, events[half:])
    r2, got = live.snapshot(sid)
    assert r2 > r1 and len(got) == len(events)

    _write(log, [_late(events)])
    r3, got = live.snapshot(sid)
    assert r3 > r2 and got[0].event_id == _late(events)["event_id"] and len(got) == len(events) + 1
    Session(events=got)  # still one consistent, time-ordered session


def test_live_sessions_take_the_agent_id_from_bank_events_only(tmp_path):
    log = tmp_path / "live.jsonl"
    base = {"session_id": "S1", "account_id": "ACC0101", "page": "login"}
    _write(log, [{**base, "ts_ms": 1, "type": "login", "source": "server", "event_id": "srv-1"},
                 {**base, "ts_ms": 2, "type": "click", "source": "client", "agent_id": "spoofed", "event_id": "c-1"}],
           mode="w")
    (row,) = LiveLog(log).recent(3)
    assert row["agent_id"] is None and row["revision"] >= 1


# ---------------------------------------------------------------- F13: live scores cached by revision
def test_live_score_is_cached_and_labelled_by_revision(tmp_path, session):
    meta, events = session
    log, receipts = tmp_path / "live.jsonl", tmp_path / "r" / "decisions.jsonl"
    half = len(events) // 2
    _write(log, events[:half], mode="w")
    c = TestClient(create_app(small_model(), receipts=receipts, live_log=log), headers=ANALYST)
    url = f"/live/score/{meta['session_id']}"

    d1 = c.get(url).json()
    n = _receipt_lines(receipts)
    assert d1["n_events"] == half == len(d1["events"])
    again = c.get(url).json()
    assert again["revision"] == d1["revision"] and again["score"]["receipt_id"] == d1["score"]["receipt_id"]
    _write(log, events[:half])  # every line resent: same event set
    again = c.get(url).json()
    assert again["revision"] == d1["revision"] and again["score"]["receipt_id"] == d1["score"]["receipt_id"]
    assert _receipt_lines(receipts) == n  # no new decision, no new receipt

    _write(log, events[half:])
    _write(log, [_late(events)])
    d2 = c.get(url).json()
    assert d2["revision"] > d1["revision"] and d2["score"]["receipt_id"] != d1["score"]["receipt_id"]
    assert d2["n_events"] == len(events) + 1 and d2["events"][0]["event_id"] == _late(events)["event_id"]
    want = c.post("/score", json={"events": d2["events"]}).json()
    assert {k: d2["score"][k] for k in SAME} == {k: want[k] for k in SAME}  # the score is for exactly these events


# ---------------------------------------------------------------- F08/F10: /score/stream
def test_stream_acknowledges_ignores_resent_events_and_rescores_late_ones(tmp_path, session):
    _, events = session
    receipts = tmp_path / "r" / "decisions.jsonl"
    c = TestClient(create_app(small_model(), receipts=receipts), headers=ANALYST)
    sid = events[0]["session_id"]

    def post(evs, reset=False):
        return c.post("/score/stream", json={"session_id": sid, "events": evs, "reset": reset})

    r = post(events[:10], reset=True)
    assert r.status_code == 200, r.text
    assert (r.headers["x-kya-accepted"], r.headers["x-kya-duplicates"], r.headers["x-kya-revision"]) == ("10", "0", "10")
    n = _receipt_lines(receipts)
    again = post(events[:10])  # the client never saw the answer and resends
    assert (again.headers["x-kya-accepted"], again.headers["x-kya-duplicates"]) == ("0", "10")
    assert again.json()["receipt_id"] == r.json()["receipt_id"] and _receipt_lines(receipts) == n

    post(list(reversed(events[10:20])))  # one batch out of order: sorted on arrival
    post(events[25:])
    late = post(events[20:25])  # arrives after later events
    assert late.headers["x-kya-revision"] == str(len(events))
    want = c.post("/score", json={"events": events}).json()
    assert {k: late.json()[k] for k in SAME} == {k: want[k] for k in SAME}


# ---------------------------------------------------------------- F09/F10: the bank's POST /events
@pytest.fixture()
def bank(tmp_path):
    log = tmp_path / "live.jsonl"
    return TestClient(create_bank(log_path=log)), log


def _rows(log: Path):
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()] if log.exists() else []


def _ui(sid, acc="ACC0101", n=3, t0=1_800_000_000_000, **extra):
    return [{"session_id": sid, "account_id": acc, "ts_ms": t0 + 10 * i, "type": "click", "page": "balance",
             "target": "btn", "seq": i, "event_id": f"{sid}-c{i}", **extra} for i in range(n)]


def _login(client, sid, acc="ACC0101"):
    r = client.post("/api/login", json={"account_id": acc, "password": "demo", "session_id": sid})
    assert r.status_code == 200, r.text


def test_events_need_a_login_of_that_account(bank):
    client, log = bank
    r = client.post("/events", json=_ui("S1"))
    assert r.status_code == 200 and r.json()["accepted"] == 0 and len(r.json()["rejected"]) == 3
    assert not _rows(log)
    _login(client, "S1")
    assert client.post("/events", json=_ui("S1", acc="ACC0102")).json()["accepted"] == 0  # another account
    ack = client.post("/events", json=_ui("S1")).json()
    assert ack == {"accepted": 3, "acked": ["S1-c0", "S1-c1", "S1-c2"], "duplicates": 0, "rejected": []}
    clicks = [x for x in _rows(log) if x["type"] == "click"]
    assert len(clicks) == 3 and all(x["source"] == "client" for x in clicks)


@pytest.mark.parametrize("bad", [{"type": "txn_initiate", "amount_inr": 10.0, "payee_id": "P1"},
                                 {"type": "login"}, {"type": "api_call"}, {"source": "server"},
                                 *({f: v} for f, v in zip(BANK_ONLY_FIELDS,
                                                          (5.0, "P1", True, "5411", "T1", "tok", "agent-x")))])
def test_client_telemetry_cannot_carry_bank_events_or_fields(bank, bad):
    client, log = bank
    _login(client, "S1")
    before = len(_rows(log))
    ev = {**_ui("S1", n=1)[0], **bad}
    if bad.get("type") not in (None, "txn_initiate"):
        ev.pop("target")
    r = client.post("/events", json=[ev])
    assert r.status_code == 200 and r.json()["accepted"] == 0
    assert r.json()["rejected"][0]["event_id"] == ev["event_id"]  # refused, so the browser drops it
    assert len(_rows(log)) == before


def test_resent_events_are_acknowledged_again_but_logged_once(bank):
    client, log = bank
    _login(client, "S1")
    evs = _ui("S1", n=5)
    client.post("/events", json=evs[:3])
    ack = client.post("/events", json=evs).json()  # the first reply was lost: everything is resent
    assert ack["accepted"] == 2 and ack["duplicates"] == 3 and ack["acked"] == [e["event_id"] for e in evs]
    clicks = [x["event_id"] for x in _rows(log) if x["type"] == "click"]
    assert sorted(clicks) == sorted(e["event_id"] for e in evs)


def test_bank_events_carry_ids_and_a_logged_out_session_can_deliver_its_last_batch(bank):
    client, log = bank
    _login(client, "S1")
    client.post("/api/logout", headers={"X-Session-Id": "S1"})
    assert client.post("/events", json=_ui("S1")).json()["accepted"] == 3
    server = [x for x in _rows(log) if x["source"] == "server"]
    assert server and all(x["event_id"].startswith("srv-") for x in server)
    assert len({x["event_id"] for x in _rows(log)}) == len(_rows(log))


def test_a_session_id_cannot_switch_accounts(bank):
    client, _ = bank
    _login(client, "S1", "ACC0101")
    r = client.post("/api/login", json={"account_id": "ACC0102", "password": "demo", "session_id": "S1"})
    assert r.status_code == 409


def test_a_restarted_bank_takes_the_last_batch_and_still_knows_resends(tmp_path):
    """The run sheet restarts the bank between participants; a late or resent batch must not be lost or doubled."""
    log = tmp_path / "live.jsonl"
    first = TestClient(create_bank(log_path=log))
    _login(first, "S1")
    evs = _ui("S1", n=5)
    first.post("/events", json=evs[:3])
    ack = TestClient(create_bank(log_path=log)).post("/events", json=evs).json()
    assert ack["accepted"] == 2 and ack["duplicates"] == 3 and not ack["rejected"]


def test_recordings_drop_resent_events(tmp_path):
    from generator.humans.validate import load_jsonl

    log = tmp_path / "live.jsonl"
    evs = _ui("S1", n=4)
    _write(log, evs + evs[:2], mode="w")
    assert len(load_jsonl([log])[0]["S1"]) == 4


def test_a_duplicated_tab_does_not_reuse_event_ids():
    """Two page loads with the same session id and seq (the harness starts both the same way) get different ids."""
    (a, _), (b, _) = _harness(), _harness()
    assert [e["seq"] for e in a] == [e["seq"] for e in b] and a[0]["session_id"] == b[0]["session_id"]
    assert not {e["event_id"] for e in a} & {e["event_id"] for e in b}


# ---------------------------------------------------------------- F10: the browser logger resends until acked
def _harness(*fails):
    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    out = subprocess.run([node, str(ROOT / "tests/logger_harness.js"), str(ROOT / "mockbank/static/logger.js"),
                          ",".join(fails)], capture_output=True, text=True, timeout=30, check=True)
    posted = [json.loads(x) for x in out.stdout.splitlines() if x.strip()]
    return posted, json.loads(out.stderr.strip().splitlines()[-1])


def test_logger_keeps_events_until_acknowledged_and_the_bank_logs_each_once(tmp_path):
    clean, state = _harness()
    assert state == {"pending": 0, "posts": 1}
    ids = [e["event_id"] for e in clean]
    assert len(ids) == len(set(ids)) and [e["seq"] for e in clean] == list(range(len(clean)))

    posted, state = _harness("net", "500", "lost")  # no reply, a server error, then a reply lost after logging
    assert state == {"pending": 0, "posts": 4}
    ids = sorted({e["event_id"] for e in posted})  # ids carry a page-load tag, so each run has its own
    assert len(ids) == len(clean)
    assert len(posted) == 2 * len(ids)

    log = tmp_path / "live.jsonl"
    client = TestClient(create_bank(log_path=log))
    _login(client, posted[0]["session_id"], "ACC0001")
    half = len(posted) // 2
    client.post("/events", json=posted[:half])
    client.post("/events", json=posted[half:])
    logged = [x for x in _rows(log) if x["source"] == "client"]
    assert sorted(x["event_id"] for x in logged) == sorted(ids)


# ---------------------------------------------------------------- F13: the dashboard shows its revision's score
def test_dashboard_keeps_the_newest_revision_and_its_own_score(tmp_path, session):
    """Serve the dashboard with a newer /live/score answer first and an older one after: the leaf must keep showing
    the newer revision, its events and its receipt."""
    sync_api = pytest.importorskip("playwright.sync_api")
    meta, events = session
    sid = meta["session_id"]
    log = tmp_path / "live.jsonl"
    _write(log, events[:20], mode="w")
    c = TestClient(create_app(small_model(), receipts=tmp_path / "r" / "d.jsonl", live_log=log), headers=ANALYST)
    old = c.get(f"/live/score/{sid}").json()
    _write(log, events[20:])
    new = c.get(f"/live/score/{sid}").json()
    assert new["revision"] > old["revision"] and new["score"]["receipt_id"] != old["score"]["receipt_id"]
    row = c.get("/live/sessions").json()["sessions"][0]

    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    served = []

    def handle(route):
        url = route.request.url
        if url.startswith("http://kya.test/dashboard?"):
            return route.fulfill(status=200, content_type="text/html", body=html)
        if url.startswith("http://kya.test/live/sessions"):
            return route.fulfill(status=200, content_type="application/json",
                                 body=json.dumps({"log": "x", "sessions": [row], "skipped_lines": 0}))
        if url.startswith("http://kya.test/live/score/"):
            body = new if not served else old  # the newest first, then a stale answer on every later poll
            served.append(body["revision"])
            return route.fulfill(status=200, content_type="application/json", body=json.dumps(body))
        return route.fulfill(status=404, body="")

    pw = sync_api.sync_playwright().start()
    try:
        try:
            browser = pw.chromium.launch(headless=True)
        except Exception as exc:  # Chromium not installed: python -m playwright install chromium
            pytest.skip(f"no Chromium for Playwright: {exc}")
        page = browser.new_page()
        page.route("**/*", handle)
        page.goto("http://kya.test/dashboard?live=1")
        page.wait_for_selector("[data-revision]")
        while len(served) < 4:
            page.wait_for_timeout(200)
        leaf = page.locator("[data-revision]").first
        assert leaf.get_attribute("data-revision") == str(new["revision"])
        assert leaf.locator('[data-k="check"]').inner_text().startswith(f"Revision {new['revision']}:")
        assert f"these {new['n_events']} events" in leaf.locator('[data-k="check"]').inner_text()
        assert leaf.locator('[data-k="receipt"]').get_attribute("title") == new["score"]["receipt_id"]
        browser.close()
    finally:
        pw.stop()

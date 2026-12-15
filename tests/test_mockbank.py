import json

import pytest
from fastapi.testclient import TestClient

from kya.schema import Event, Session, read_sessions
from mockbank.app import create_app


@pytest.fixture()
def bank(tmp_path):
    log = tmp_path / "live.jsonl"
    return TestClient(create_app(log_path=log)), log


def lines(log):
    return [json.loads(x) for x in log.read_text().splitlines() if x.strip()]


def client_events(sid="sess-1", acc="ACC0001", t0=1_700_000_000_000):
    return [
        {"session_id": sid, "account_id": acc, "ts_ms": t0, "type": "page_view", "page": "login",
         "user_agent": "Mozilla/5.0 (synthetic)", "webdriver_flag": False, "headless_hints": {"plugins": 3},
         "viewport": {"w": 1280, "h": 800, "screen_w": 1440, "screen_h": 900}, "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 400, "type": "focus", "page": "login",
         "target": "account_id", "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 650, "type": "key", "page": "login",
         "target": "account_id", "key_phase": "down", "key_class": "char", "trusted": True, "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 730, "type": "key", "page": "login",
         "target": "account_id", "key_phase": "up", "key_class": "char", "key_interval_ms": 80, "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 760, "type": "input_change", "page": "login",
         "target": "account_id", "value_len": 1, "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 2100, "type": "click", "page": "login",
         "target": "login_btn", "pointer": {"x": 210.5, "y": 330}, "trusted": True, "source": "client"},
        {"session_id": sid, "account_id": acc, "ts_ms": t0 + 2110, "type": "form_submit", "page": "login",
         "target": "login_form", "source": "client"},
    ]


def test_post_events_appends_valid_jsonl(bank):
    client, log = bank
    evs = client_events()
    assert client.post("/api/login", json={"account_id": "ACC0001", "password": "demo", "session_id": "sess-1"}).status_code == 200
    n = len(lines(log))  # the bank's own api_call and login events
    r = client.post("/events", json=evs)
    assert r.status_code == 200 and r.json() == {"accepted": len(evs), "acked": [], "duplicates": 0, "rejected": []}
    rows = lines(log)[n:]
    assert len(rows) == len(evs)
    for row in rows:
        Event.model_validate(row)
    Session(events=[Event.model_validate(x) for x in rows])


def test_post_events_rejects_bad_event(bank):
    client, log = bank
    bad = client_events()[:1]
    bad[0]["type"] = "keystroke"
    assert client.post("/events", json=bad).status_code == 422
    assert client.post("/events", content=b"not json").status_code == 422
    assert not log.exists()


def test_server_side_flow_emits_schema_events(bank):
    client, log = bank
    sid = "sess-flow"
    h = {"X-Session-Id": sid, "X-KYA-Page": "login", "User-Agent": "synthetic-test"}
    assert client.post("/api/login", json={"account_id": "ACC0002", "password": "wrong"}, headers=h).status_code == 401
    r = client.post("/api/login", json={"account_id": "ACC0002", "password": "demo"}, headers=h)
    assert r.status_code == 200 and r.json()["session_id"] == sid
    bal = client.get("/api/balance", headers=h).json()
    assert bal["account_id"] == "ACC0002"
    saved = bal["payees"][0]["payee_id"]

    # transfer to a saved payee: not new
    t1 = client.post("/api/transfer", json={"payee_id": saved, "amount_inr": 100}, headers=h).json()
    assert t1["payee_new"] is False
    # add payee, transfer with a mandate from an agent: new payee
    assert client.post("/api/payee", json={"payee_id": "PAYNEW1", "name": "x"}, headers=h).status_code == 200
    ha = {**h, "X-Agent-Id": "agent-demo", "X-KYA-Mandate": "signed.token.here"}
    t2 = client.post("/api/transfer", json={"payee_id": "PAYNEW1", "amount_inr": 2500}, headers=ha).json()
    assert t2["payee_new"] is True
    c = client.post("/api/confirm", json={"txn_id": t2["txn_id"]}, headers=h)
    assert c.status_code == 200 and c.json()["status"] == "executed"
    # merchant payment carries an MCC
    t3 = client.post("/api/pay", json={"merchant_id": "MER001", "amount_inr": 300}, headers=h).json()
    assert client.post("/api/confirm", json={"txn_id": t3["txn_id"]}, headers=h).status_code == 200
    assert client.post("/api/transfer", json={"payee_id": "NOPE", "amount_inr": 1}, headers=h).status_code == 400
    assert client.post("/api/logout", headers=h).status_code == 200
    assert client.get("/api/balance", headers=h).status_code == 401

    sessions = read_sessions(str(log))
    assert set(sessions) == {sid}
    evs = sessions[sid].events
    types = [e.type for e in evs]
    for t in ("login", "api_call", "txn_initiate", "mandate_present", "txn_confirm", "logout"):
        assert t in types
    assert all(e.source == "server" and e.account_id == "ACC0002" for e in evs)
    txns = [e for e in evs if e.type == "txn_initiate"]
    assert [e.payee_new for e in txns] == [False, True, False]
    assert txns[1].mandate == "signed.token.here" and txns[1].agent_id == "agent-demo"
    assert txns[2].mcc == "5411"


def test_recording_bank_numbers_logins_per_account(tmp_path):
    client = TestClient(create_app(tmp_path / "live.jsonl", recording=True))

    def login(account_id):
        response = client.post("/api/login", json={"account_id": account_id, "password": "demo"})
        assert response.status_code == 200
        return response.json()

    assert login("ACC0017")["recording"] == {"participant": "P17", "task": "T1"}
    assert "recording" not in login("ACC0110")
    assert login("ACC0100")["recording"] == {"participant": "P100", "task": "T1"}
    assert login("ACC0017")["recording"] == {"participant": "P17", "task": "T2"}


def test_normal_bank_does_not_tag_participant_account(tmp_path, monkeypatch):
    monkeypatch.setenv("KYA_RECORDING", "1")
    client = TestClient(create_app(tmp_path / "live.jsonl", recording=False))
    response = client.post("/api/login", json={"account_id": "ACC0017", "password": "demo"})
    assert response.status_code == 200
    assert "recording" not in response.json()


def test_recording_bank_counts_earlier_server_logins_in_raw(tmp_path, monkeypatch):
    monkeypatch.setenv("KYA_RECORDING", "1")
    data_dir = tmp_path / "data"
    archive = data_dir / "raw" / "earlier.jsonl"
    archive.parent.mkdir(parents=True)
    login = {"type": "login", "source": "server", "account_id": "ACC0017"}
    archive.write_text("".join(json.dumps(row) + "\n" for row in [
        login, {**login, "source": "client"}, {**login, "account_id": "ACC0018"}, {**login, "type": "api_call"},
    ]))
    client = TestClient(create_app(data_dir / "live.jsonl"))
    response = client.post("/api/login", json={"account_id": "ACC0017", "password": "demo"})
    assert response.status_code == 200
    assert response.json()["recording"] == {"participant": "P17", "task": "T2"}


def test_recording_without_url_code_passes_consented_validation(tmp_path, capsys):
    import shutil
    import subprocess
    from pathlib import Path

    from generator.humans.validate import main

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parent.parent
    log = tmp_path / "live.jsonl"
    client = TestClient(create_app(log, recording=True))
    login_page = client.get("/")
    assert login_page.url.path == "/login" and not login_page.url.query
    responses = []
    for account in ("ACC0016", "ACC0017"):
        sid = f"recording-{account}"
        response = client.post("/api/login", json={"account_id": account, "password": "demo", "session_id": sid})
        assert response.status_code == 200
        assert client.post("/events", json=client_events(sid, account)).json()["accepted"] == 7
        responses.append(response.json())
        assert client.post("/api/logout", headers={"X-Session-Id": sid}).status_code == 200

    result = subprocess.run(
        [node, str(root / "tests/logger_tasks_harness.js"), str(root / "mockbank/static/logger.js"),
         str(root / "mockbank/static/login.html"), json.dumps(responses)],
        capture_output=True, text=True, timeout=30, check=True,
    )
    views = json.loads(result.stdout)
    assert [(view["page"], view["session_id"], view["account_id"], view["meta"]) for view in views] == [
        (page, response["session_id"], response["account_id"], {"participant": participant, "task": "T1"})
        for response, participant in zip(responses, ("P16", "P17"), strict=True)
        for page in ("login", "balance")
    ]
    assert client.post("/events", json=views).json()["accepted"] == len(views)
    sessions = read_sessions(str(log))
    assert set(sessions) == {response["session_id"] for response in responses}
    for response in responses:
        assert {event.account_id for event in sessions[response["session_id"]].events} == {response["account_id"]}
    assert main(["--consented", str(log)]) == 0
    output = capsys.readouterr().out
    assert "P16/T1" in output and "P17/T1" in output and "2 session(s), all valid" in output


def test_pages_and_logger_served(bank):
    client, _ = bank
    for p in ("login", "balance", "payee", "transfer", "pay", "confirm"):
        r = client.get(f"/{p}")
        assert r.status_code == 200 and "/static/logger.js" in r.text
    js = client.get("/static/logger.js")
    assert js.status_code == 200 and "/events" in js.text


def test_logger_js_emits_only_schema_types_and_fields():
    """Static check: every type and field name the JS logger writes exists in kya/schema.py."""
    import re
    from pathlib import Path

    from kya.schema import EVENT_TYPES

    src = Path(__file__).resolve().parent.parent.joinpath("mockbank/static/logger.js").read_text()
    emitted = set(re.findall(r'emit\("([a-z_]+)"', src))
    assert emitted and emitted <= set(EVENT_TYPES)
    fields = set(re.findall(r"\b([a-z_]+):", src.split("// ---- listeners ----")[1].split("window.KYA =")[0]))
    known = set(Event.model_fields) | {"x", "y", "w", "h", "screen_w", "screen_h", "passive"}
    assert fields <= known, fields - known


def test_logger_js_runtime_output_matches_schema(tmp_path):
    """Execute logger.js in Node with a DOM shim; every posted event must validate as one Session."""
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([node, str(root / "tests/logger_harness.js"), str(root / "mockbank/static/logger.js")],
                         capture_output=True, text=True, timeout=30, check=True).stdout
    p = tmp_path / "js.jsonl"
    p.write_text(out)
    sessions = read_sessions(str(p))
    assert len(sessions) == 1
    (sess,) = sessions.values()
    types = {e.type for e in sess.events}
    assert {"page_view", "key", "input_change", "click", "form_submit", "paste", "focus", "blur"} <= types
    assert all(e.account_id == "ACC0001" and e.source == "client" for e in sess.events)
    views = [e for e in sess.events if e.type == "page_view"]
    assert views and all(e.meta == {"participant": "P07", "task": "T2"} for e in views)  # name= is never read


def test_root_redirect_keeps_participant_codes(bank):
    c, _ = bank
    r = c.get("/?participant=P07&task=T2", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/login?participant=P07&task=T2"
    assert c.get("/", follow_redirects=False).headers["location"] == "/login"


def test_logger_numbers_tasks_across_logouts():
    """One ?participant= per person; each login after a logout in the same tab is the next task (T1, T2, ...)."""
    import json
    import shutil
    import subprocess
    from pathlib import Path

    node = shutil.which("node")
    if not node:
        pytest.skip("node not installed")
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run(
        [node, str(root / "tests/logger_tasks_harness.js"), str(root / "mockbank/static/logger.js"),
         str(root / "mockbank/static/login.html")],
        capture_output=True, text=True, timeout=30, check=True,
    ).stdout
    rows = {r["label"]: r for r in map(json.loads, out.splitlines())}
    seen = {k: r["tags"] for k, r in rows.items()}
    # P17 in P16's old tab: a fresh session whose buffered events carry only P17's code
    assert rows["new person P17"]["sid"] != rows["reload, same code"]["sid"]
    assert rows["new person P17"]["buffered"] == [{"participant": "P17", "task": "T1"}]
    assert rows["explicit redo"]["buffered"] == [{"participant": "P17", "task": "T3"}]
    # a login page in a recording tab closes an earlier login that never logged out: next task, new session
    assert rows["Back to login, logs in again"]["tags"] == {"participant": "P18", "task": "T2"}
    assert rows["Back to login, logs in again"]["sid"] != rows["P18 logs in, skips logout"]["sid"]
    assert rows["next person opened while logged in"]["tags"] == {"participant": "P19", "task": "T1"}
    assert rows["next person opened while logged in"]["buffered"] == [{"participant": "P19", "task": "T1"}]
    # tabs without a code (agents, the demo) are unchanged
    assert rows["agent back on login"]["sid"] == rows["agent logs in"]["sid"]
    assert rows["agent back on login"]["tags"] is None
    assert seen["no code"] is None
    assert seen["start P16"] == {"participant": "P16", "task": "T1"}
    assert seen["after logout 1"] == {"participant": "P16", "task": "T2"}
    assert seen["after logout 2"] == {"participant": "P16", "task": "T3"}
    assert seen["reload, same code"] == {"participant": "P16", "task": "T3"}  # reopening the link does not reset
    assert seen["new person P17"] == {"participant": "P17", "task": "T1"}
    assert seen["explicit redo"] == {"participant": "P17", "task": "T3"}
    assert seen["after redo"] == {"participant": "P17", "task": "T4"}
    assert seen["bad code ignored"] == {"participant": "P17", "task": "T4"}
    assert seen["server tags"] == {"participant": "P17", "task": "T1"}
    assert rows["server tags"]["buffered"] == [{"participant": "P17", "task": "T1"}] * 2
    assert seen["invalid server tags ignored"] == seen["server tags"]

    for label in ("account after logout", "account after Back"):
        page = rows[label]
        assert page["tags"] is None and page["stored"] is None and page["lock"] is None
        assert page["placeholder"] == "ACC0001" and page["noteHidden"]
    back = rows["account after Back"]
    assert back["sid"] != back["staleSid"]
    assert [(e["session_id"], e["account_id"], e["meta"]) for e in back["flushed"]] == [
        (back["staleSid"], "ACC0016", {"participant": "P16", "task": "T1"}),
        (back["staleSid"], "ACC0016", {"participant": "P16", "task": "T1"}),
    ]
    linked = rows["linked account after logout"]
    assert linked["tags"] == {"participant": "P16", "task": "T2"}
    assert linked["stored"] == {"participant": "P16", "task": "T2", "by": "link"}
    assert linked["lock"] == linked["placeholder"] == "ACC0016" and not linked["noteHidden"]


def test_pages_and_scripts_are_revalidated(bank):
    c, _ = bank
    for path in ("/static/logger.js", "/login", "/confirm"):
        assert c.get(path).headers["cache-control"] == "no-cache", path

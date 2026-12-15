"""The stage bank asks the KYA service before paying and obeys it. Both apps run in process on a shared log."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from demo import scripted_agent
from kya.api import create_app as kya_app
from mockbank import enforce
from mockbank.app import create_app as bank_app
from mockbank.enforce import KYAGate
from tests.kya_fixtures import small_model

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def stage(tmp_path):
    """(bank client, bank app, scorer client, lines the bank terminal prints, change(body) applied to KYA's answer)"""
    log, lines, change = tmp_path / "live.jsonl", [], []
    scorer = TestClient(kya_app(small_model(), receipts=tmp_path / "receipts" / "d.jsonl", live_log=log))

    def get(url):
        body = scorer.get(url).json()
        for f in change:
            f(body)
        return body

    app = bank_app(log, False, gate=KYAGate("http://127.0.0.1:8000/", get, lines.append))
    yield TestClient(app), app, scorer, lines, change


def drive(bank, case, account="ACC0103"):
    def request(method, path, body, headers):
        r = bank.request(method, path, json=body, headers=headers)
        return r.status_code, r.json()
    return scripted_agent.run(case, account, 2500.0, request, pause=lambda s: None, log=lambda s: None)


def act(action):
    return lambda body: body["score"].update(action=action)


def test_redirected_payment_never_leaves_the_account(stage):
    bank, app, scorer, lines, _ = stage
    out = drive(bank, "injected", "ACC0104")
    assert out["bank_status"] == 403 and not out["confirmed"]
    assert out["balance_before"] == out["balance_after"] == app.state.accounts["ACC0104"]["balance_inr"]
    assert "txn_confirm" not in app.state.log.path.read_text()
    shown = scorer.get(f"/live/score/{out['session_id']}").json()["score"]
    assert shown["action"] == "block"  # what the dashboard shows is what the bank enforced
    assert "KYA says block" in lines[-1] and "not paid" in lines[-1]
    assert bank.post("/api/confirm", json={"txn_id": out["txn_id"]},
                     headers={"X-Session-Id": out["session_id"]}).status_code == 404  # no second try


def test_the_enforced_receipt_is_in_the_signed_log(stage, tmp_path):
    bank, _, _, lines, _ = stage
    drive(bank, "injected", "ACC0104")
    receipts = [json.loads(x) for x in (tmp_path / "receipts" / "d.jsonl").read_text().splitlines()]
    printed = lines[-1].rsplit(" ", 1)[1]
    assert printed != "None" and any(printed in json.dumps(r) for r in receipts)


@pytest.mark.parametrize("action, status, moved", [("allow", 200, 2500), ("step_up", 428, 0), ("hold", 403, 0),
                                                   ("block", 403, 0), ("something new", 403, 0)])
def test_each_decision_is_obeyed(stage, action, status, moved):
    bank, _, _, _, change = stage
    change.append(act(action))
    out = drive(bank, "legit")
    assert out["bank_status"] == status and out["balance_before"] - out["balance_after"] == moved


def test_step_up_pays_after_the_code(stage, monkeypatch):
    bank, app, _, _, change = stage
    change.append(act("step_up"))
    monkeypatch.setattr("mockbank.app.secrets.randbelow", lambda _: 123456)
    out = drive(bank, "legit")
    before = app.state.accounts["ACC0103"]["balance_inr"]
    headers = {"X-Session-Id": out["session_id"]}
    body = {"txn_id": out["txn_id"], "approval_code": "123456"}
    assert bank.post("/api/confirm", json=body, headers=headers).json()["status"] == "executed"
    assert app.state.accounts["ACC0103"]["balance_inr"] == before - 2500


def wrong(**fields):
    return lambda body: next(e for e in body["events"] if e["type"] == "txn_initiate").update(fields)


def offline(body):
    raise ConnectionRefusedError("no KYA service")


@pytest.mark.parametrize("fault", [
    offline, lambda b: b.pop("score"), lambda b: b.update(events=[]), lambda b: b.update(session_id="other"),
    wrong(amount_inr=1.0), wrong(payee_id="OTHER"), wrong(txn_id="other"), wrong(mandate=None), wrong(source="client"),
    wrong(ts_ms=0)])
def test_no_money_moves_without_a_matching_answer(stage, fault):
    bank, _, _, lines, change = stage
    change.append(fault)
    out = drive(bank, "legit")
    assert out["bank_status"] == 503 and out["balance_before"] == out["balance_after"]
    assert "no usable answer" in lines[-1]


def test_off_unless_asked_for(tmp_path, monkeypatch):
    monkeypatch.delenv("KYA_GATE", raising=False)
    assert drive(TestClient(bank_app(tmp_path / "a.jsonl")), "injected")["confirmed"]
    monkeypatch.setenv("KYA_GATE", "http://127.0.0.1:8000")
    seen = []
    monkeypatch.setattr(enforce.KYAGate.__init__, "__defaults__", (lambda url: seen.append(url) or {}, None))
    assert drive(TestClient(bank_app(tmp_path / "b.jsonl")), "injected")["bank_status"] == 503
    assert seen and seen[0].startswith("http://127.0.0.1:8000/live/score/")
    with pytest.raises(ValueError):
        bank_app(tmp_path / "c.jsonl", True)  # recordings stay on their own bank


def test_confirm_page_shows_a_refusal_as_final():
    page = (ROOT / "mockbank/static/confirm.html").read_text(encoding="utf-8")
    assert "err.status === 403" in page and "err.status = r.status" in (ROOT / "mockbank/static/bank.js").read_text()
    assert "fresh session" in (ROOT / "mockbank/static/login.html").read_text(encoding="utf-8")
    if shutil.which("node"):
        subprocess.run(["node", "--check", str(ROOT / "mockbank/static/bank.js")], check=True)

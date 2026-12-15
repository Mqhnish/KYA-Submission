"""Isolated authorisation checks. The mock second factor never goes into the event log."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from demo.gate import PaymentGate
from kya.features import SessionState
from mockbank.app import create_app


def login(client):
    result = client.post("/api/login", headers={"User-Agent": "Mozilla/5.0"}, json={"account_id": "ACC0103", "password": "demo"})
    return {"X-Session-Id": result.json()["session_id"], "User-Agent": "Mozilla/5.0"}


def transfer(client, headers, amount=100, payee="PAY0103A"):
    return client.post("/api/transfer", headers=headers, json={"payee_id": payee, "amount_inr": amount}).json()["txn_id"]


def confirm(client, headers, txn, code=None):
    return client.post("/api/confirm", headers=headers, json={"txn_id": txn, "approval_code": code})


def test_owner_check_is_bound_and_single_use(tmp_path, monkeypatch):
    log = tmp_path / "bank.jsonl"
    app = create_app(log, False, gate=lambda *_: "step_up")
    monkeypatch.setattr("mockbank.app.secrets.randbelow", lambda _: 789234)
    before = app.state.accounts["ACC0103"]["balance_inr"]
    with TestClient(app) as client:
        headers = login(client)
        txn = transfer(client, headers)
        r = confirm(client, headers, txn)
        assert r.status_code == 428 and "789234" not in r.text
        assert confirm(client, login(client), txn, "789234").status_code == 404
        assert confirm(client, headers, txn, "000000").status_code == 428
        assert app.state.accounts["ACC0103"]["balance_inr"] == before
        with ThreadPoolExecutor(2) as pool:
            replies = list(pool.map(lambda _: confirm(client, headers, txn, "789234").status_code, range(2)))
        assert sorted(replies) == [200, 404]
        assert app.state.accounts["ACC0103"]["balance_inr"] == before - 100
        assert "approval_code" not in log.read_text()


@pytest.mark.parametrize("action", ["hold", "block", "unknown", "error"])
def test_closed_on_non_allow_or_unavailable(tmp_path, action):
    def decide(*args):
        if action == "error":
            raise OSError("offline")
        return action

    app = create_app(tmp_path / "bank.jsonl", False, gate=decide)
    before = app.state.accounts["ACC0103"]["balance_inr"]
    with TestClient(app) as client:
        headers = login(client)
        txn = transfer(client, headers)
        assert confirm(client, headers, txn, "123456").status_code == (503 if action == "error" else 403)
        assert app.state.accounts["ACC0103"]["balance_inr"] == before
        assert "txn_confirm" not in app.state.log.path.read_text()


@pytest.mark.parametrize("amount,new,expected", [(10000, False, 428), (10001, False, 403), (100, True, 403)])
def test_sparse_recovery_requires_bank_history_and_cap(tmp_path, amount, new, expected):
    path = tmp_path / "bank.jsonl"
    model = SimpleNamespace(score=lambda *a, **kw: (SimpleNamespace(action="block"), {"codes": []}),
                            new_state=lambda _: SessionState())
    with TestClient(create_app(path, False, gate=PaymentGate(model, path))) as client:
        headers = login(client)
        if new:
            client.post("/api/payee", headers=headers, json={"payee_id": "NEW"})
        txn = transfer(client, headers, amount, "NEW" if new else "PAY0103A")
        assert confirm(client, headers, txn).status_code == expected


def test_reject_stale_transaction_and_recording_mode(tmp_path):
    path = tmp_path / "bank.jsonl"
    gate = PaymentGate(None, path)
    with pytest.raises(ValueError):
        create_app(path, True, gate=gate)
    with TestClient(create_app(path, False, gate=gate)) as client:
        headers = login(client)
        txn = transfer(client, headers)
        transfer(client, headers, 200)
        assert confirm(client, headers, txn).status_code == 503


@pytest.mark.parametrize("expired", [True, False])
def test_expired_or_exhausted_challenge_never_debits(tmp_path, monkeypatch, expired):
    app = create_app(tmp_path / "bank.jsonl", False, gate=lambda *_: "step_up")
    monkeypatch.setattr("mockbank.app.secrets.randbelow", lambda _: 112233)
    with TestClient(app) as client:
        headers = login(client)
        txn = transfer(client, headers)
        assert confirm(client, headers, txn).status_code == 428
        if expired:
            import mockbank.app as bank
            monkeypatch.setattr(bank, "time", SimpleNamespace(time=bank.time.time, monotonic=lambda: float("inf")))
        else:
            for _ in range(3):
                assert confirm(client, headers, txn, "010101").status_code == 428
        assert confirm(client, headers, txn, "112233").status_code == 403
        assert "txn_confirm" not in app.state.log.path.read_text()

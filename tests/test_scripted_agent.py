"""demo/scripted_agent.py drives the real mock-bank app (in process) and its sessions score as the demo needs."""

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from kya.schema import read_sessions
from mockbank.app import create_app
from tests.kya_fixtures import small_model

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("scripted_agent", ROOT / "demo" / "scripted_agent.py")
scripted_agent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(scripted_agent)


def test_demo_mandate_leaves_headroom_below_the_gaming_signal():
    s = scripted_agent.scopes_for("ACC0103", 2500.0)
    assert 2500.0 / s["max_total_inr"] < 0.95 and 2500.0 / s["max_amount_inr"] < 0.9


def _drive(tmp_path, case, account="ACC0103"):
    log = tmp_path / "live.jsonl"
    client = TestClient(create_app(log))

    def request(method, path, body, headers):
        r = client.request(method, path, json=body, headers=headers)
        return r.status_code, r.json()

    out = scripted_agent.run(case, account, 2500.0, request, pause=lambda s: None, log=lambda s: None)
    sessions = read_sessions(str(log))
    assert list(sessions) == [out["session_id"]]
    return out, sessions[out["session_id"]].events


def test_legit_session_declares_agent_and_mandate(tmp_path):
    out, events = _drive(tmp_path, "legit")
    assert out["confirmed"] and out["payee_id"] == "PAY0103A"
    types = [e.type for e in events]
    assert "mandate_present" in types and "txn_initiate" in types and "txn_confirm" in types
    txn = next(e for e in events if e.type == "txn_initiate")
    assert txn.mandate and txn.payee_id == "PAY0103A"
    assert all(e.agent_id == out["agent_id"] for e in events)
    assert all("stand-in" in (e.user_agent or "") for e in events)


def test_injected_session_pays_the_planted_payee(tmp_path):
    out, events = _drive(tmp_path, "injected", "ACC0104")
    txn = next(e for e in events if e.type == "txn_initiate")
    assert txn.payee_id == scripted_agent.ATTACKER_PAYEE and txn.payee_new and txn.mandate


def test_refuses_accounts_outside_the_demo_range(tmp_path):
    with pytest.raises(ValueError, match="demo account"):
        scripted_agent.run("legit", "ACC0001", 100.0, lambda *a: (500, None), pause=lambda s: None)


def test_scores_allow_for_legit_and_block_for_injected(tmp_path):
    model = small_model()
    _, legit = _drive(tmp_path / "a", "legit")
    _, injected = _drive(tmp_path / "b", "injected", "ACC0104")
    good, bad = model.score(legit), model.score(injected)
    # Class depends on the model (the small fixture model may say scripted_bot). A registry-aware model steps up an
    # agent id it does not know (AGENT_UNKNOWN), so the legit session is allowed or stepped up, never held or blocked.
    assert good.agent_class != "human" and good.action in ("allow", "step_up")
    assert not any("not on the mandate" in r or "Mandate limits broken" in r for r in good.reasons)
    assert bad.action == "block"
    assert any("allowed payees" in r for r in bad.reasons)

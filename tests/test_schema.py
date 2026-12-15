import json

import pytest
from pydantic import ValidationError

from kya.schema import ACTIONS, AGENT_CLASSES, EVENT_TYPES, Event, ScoreResponse, Session, read_sessions


def ev(**kw):
    base = dict(session_id="s1", account_id="ACC0001", ts_ms=1_000, type="page_view", page="login")
    base.update(kw)
    return base


def test_minimal_event_valid():
    e = Event.model_validate(ev())
    assert e.target is None and e.mandate is None


def test_all_event_types_accepted():
    for t in EVENT_TYPES:
        extra = {}
        if t == "txn_initiate":
            extra = dict(amount_inr=500.0, payee_id="PAY1")
        if t == "mandate_present":
            extra = dict(mandate="tok")
        Event.model_validate(ev(type=t, **extra))


@pytest.mark.parametrize("bad", [
    dict(type="keystroke"),            # not in the enum
    dict(ts_ms=-1),
    dict(ts_ms=1.5),                   # must be integer ms
    dict(session_id=""),
    dict(unknown_field=1),             # extra fields forbidden
    dict(type="txn_initiate"),         # missing amount/payee
    dict(type="mandate_present"),      # missing token
    dict(type="click", key_phase="down"),
    dict(amount_inr=-5),
    dict(mcc="54x1"),
])
def test_invalid_events_rejected(bad):
    with pytest.raises(ValidationError):
        Event.model_validate(ev(**bad))


def test_full_transaction_event():
    e = Event.model_validate(ev(type="txn_initiate", amount_inr=1200.0, payee_id="PAY9", payee_new=True,
                                mcc="5411", mandate="abc", agent_id="agent-x", pointer={"x": 1, "y": 2},
                                client_hints={"mobile": False}, webdriver_flag=True, headless_hints={"plugins": 0}))
    assert e.pointer.x == 1 and e.payee_new is True


def test_session_order_and_consistency():
    Session.model_validate({"events": [ev(ts_ms=1), ev(ts_ms=1), ev(ts_ms=5)]})
    with pytest.raises(ValidationError):
        Session.model_validate({"events": [ev(ts_ms=5), ev(ts_ms=1)]})
    with pytest.raises(ValidationError):
        Session.model_validate({"events": [ev(), ev(account_id="ACC0002")]})
    with pytest.raises(ValidationError):
        Session.model_validate({"events": [ev(), ev(session_id="s2")]})
    with pytest.raises(ValidationError):
        Session.model_validate({"events": []})


def test_read_sessions_groups_and_sorts(tmp_path):
    p = tmp_path / "log.jsonl"
    rows = [ev(ts_ms=30), ev(session_id="s2", ts_ms=5), ev(ts_ms=10)]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    s = read_sessions(str(p))
    assert set(s) == {"s1", "s2"}
    assert [e.ts_ms for e in s["s1"].events] == [10, 30]


def test_score_response_contract():
    r = ScoreResponse(agent_class="llm_agent", trust_score=42.5, action="step_up",
                      reasons=["Payee added 20 s before transfer", "Typing cadence too regular"], latency_ms=3.2)
    # the brief's five fields plus the documented additions (docs/SCHEMA.md), all optional with defaults
    assert set(r.model_dump()) == {"agent_class", "trust_score", "action", "reasons", "latency_ms", "review_queue", "expected_costs_inr", "chosen_by", "analyst_counterfactual", "receipt_id", "mandate_check", "class_confidence"}
    assert r.review_queue is False
    assert r.expected_costs_inr is None and r.chosen_by is None and r.analyst_counterfactual is None
    assert r.receipt_id is None
    assert set(AGENT_CLASSES) == {"human", "scripted_bot", "llm_agent"}
    assert set(ACTIONS) == {"allow", "step_up", "hold", "block"}


@pytest.mark.parametrize("bad", [
    dict(agent_class="bot"), dict(trust_score=101), dict(trust_score=-1), dict(action="deny"),
    dict(reasons=[]), dict(reasons=[""]), dict(latency_ms=-1), dict(extra=1), dict(review_queue="maybe"),
    dict(chosen_by="model"), dict(receipt_id="abc"), dict(expected_costs_inr={"deny": 1.0}),
    dict(expected_costs_inr={"allow": -1.0}), dict(analyst_counterfactual={"text": "x", "audience": "customer"}),
])
def test_score_response_rejects(bad):
    base = dict(agent_class="human", trust_score=90, action="allow", reasons=["ok"], latency_ms=1.0)
    base.update(bad)
    with pytest.raises(ValidationError):
        ScoreResponse.model_validate(base)

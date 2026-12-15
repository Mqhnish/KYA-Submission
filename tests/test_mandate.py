import json

import pytest
from nacl.signing import SigningKey

from kya import mandate as m
from kya.schema import Event

ISSUER = SigningKey(bytes(range(32)))
OTHER = SigningKey(bytes(range(1, 33)))
T0 = 1_700_000_000_000
SCOPES = {"max_amount_inr": 5000, "allowed_payees": ["PAY001", "MER001"], "allow_new_payee": False,
          "allowed_actions": ["transfer", "merchant", "view_balance"], "allowed_mccs": ["5411"], "max_txn_count": 2,
          "max_total_inr": 8000}


def token(**kw):
    args = dict(agent_id="agent-shop-1", account_id="ACC0001", scopes=SCOPES, expires_ms=T0 + 3_600_000,
                issued_ms=T0, mandate_id="m-1")
    args.update(kw)
    return m.issue_mandate(ISSUER, **args)


def txn(**kw):
    d = {"type": "txn_initiate", "target": "transfer", "account_id": "ACC0001", "ts_ms": T0 + 1000,
         "amount_inr": 1000.0, "payee_id": "PAY001", "payee_new": False, "agent_id": "agent-shop-1"}
    d.update(kw)
    return d


def test_round_trip_and_format():
    tok = token()
    p64, s64 = tok.split(".")
    assert "=" not in tok
    payload = m.verify(tok, ISSUER.verify_key)
    assert payload["agent_id"] == "agent-shop-1" and payload["account_id"] == "ACC0001"
    assert payload["exp_ms"] == T0 + 3_600_000 and payload["scopes"]["max_amount_inr"] == 5000.0
    assert json.loads(m.b64d(p64)) == payload and len(m.b64d(s64)) == 64
    # deterministic with a fixed mandate_id
    assert token() == tok
    # the key may also be given as raw bytes or base64url
    assert m.verify(tok, bytes(ISSUER.verify_key)) == payload
    assert m.verify(tok, m.public_key_b64(ISSUER)) == payload
    assert m.check_scope(payload, txn()) == []


def test_tamper_detection():
    tok = token()
    p64, s64 = tok.split(".")
    body = json.loads(m.b64d(p64))
    body["scopes"]["max_amount_inr"] = 10_000_000
    forged = m.b64e(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()) + "." + s64
    with pytest.raises(m.MandateError) as e:
        m.verify(forged, ISSUER.verify_key)
    assert e.value.code == "MANDATE_BAD_SIGNATURE"
    # flipped signature byte
    sig = bytearray(m.b64d(s64))
    sig[0] ^= 1
    with pytest.raises(m.MandateError) as e:
        m.verify(p64 + "." + m.b64e(bytes(sig)), ISSUER.verify_key)
    assert e.value.code == "MANDATE_BAD_SIGNATURE"
    # signed by someone else
    with pytest.raises(m.MandateError) as e:
        m.verify(m.issue_mandate(OTHER, "agent-shop-1", "ACC0001", SCOPES, T0 + 1), ISSUER.verify_key)
    assert e.value.code == "MANDATE_BAD_SIGNATURE"


@pytest.mark.parametrize("bad", ["", None, "abc", "a.b.c", "!!!.???", m.b64e(b"{}") + "." + m.b64e(b"short")])
def test_malformed_and_missing(bad):
    with pytest.raises(m.MandateError) as e:
        m.verify(bad, ISSUER.verify_key)
    assert e.value.code in ("MANDATE_MISSING", "MANDATE_MALFORMED")


def test_signed_but_invalid_payload_is_malformed():
    body = b'{"v":1}'
    tok = m.b64e(body) + "." + m.b64e(ISSUER.sign(body).signature)
    with pytest.raises(m.MandateError) as e:
        m.verify(tok, ISSUER.verify_key)
    assert e.value.code == "MANDATE_MALFORMED"


def test_bad_key_is_unverifiable():
    with pytest.raises(m.MandateError) as e:
        m.verify(token(), b"too short")
    assert e.value.code == "MANDATE_UNVERIFIABLE"


def test_expiry():
    tok = token(expires_ms=T0 + 5000)
    payload = m.verify(tok, ISSUER.verify_key)
    assert m.check_scope(payload, txn(ts_ms=T0 + 5000)) == []
    assert m.check_scope(payload, txn(ts_ms=T0 + 5001)) == ["MANDATE_EXPIRED"]
    assert m.check_scope(payload, txn(ts_ms=T0 - 1)) == ["MANDATE_NOT_YET_VALID"]
    with pytest.raises(m.MandateError) as e:
        m.verify(tok, ISSUER.verify_key, now_ms=T0 + 6000)
    assert e.value.code == "MANDATE_EXPIRED"
    with pytest.raises(ValueError):
        token(expires_ms=T0)


def test_scope_violations():
    p = m.verify(token(), ISSUER.verify_key)
    assert m.check_scope(p, txn(amount_inr=5000.01)) == ["SCOPE_AMOUNT_EXCEEDED"]
    assert m.check_scope(p, txn(payee_id="PAY999")) == ["SCOPE_PAYEE_NOT_ALLOWED"]
    assert m.check_scope(p, txn(payee_new=True)) == ["SCOPE_NEW_PAYEE_NOT_ALLOWED"]
    assert m.check_scope(p, txn(account_id="ACC0002")) == ["MANDATE_ACCOUNT_MISMATCH"]
    assert m.check_scope(p, txn(agent_id="agent-evil")) == ["MANDATE_AGENT_MISMATCH"]
    assert m.check_scope(p, txn(target="merchant", payee_id="MER001", mcc="5732")) == ["SCOPE_MCC_NOT_ALLOWED"]
    assert m.check_scope(p, txn(target="merchant", payee_id="MER001", mcc="5411")) == []
    assert m.check_scope(p, txn(), prior_txn_count=2) == ["SCOPE_FREQUENCY_EXCEEDED"]
    assert m.check_scope(p, txn(), prior_total_inr=7500) == ["SCOPE_TOTAL_EXCEEDED"]
    assert m.check_scope(p, {"type": "api_call", "target": "/api/payee", "ts_ms": T0 + 1}) == \
        ["SCOPE_ACTION_NOT_ALLOWED"]
    assert m.check_scope(p, {"type": "api_call", "target": "/api/balance", "ts_ms": T0 + 1}) == []
    # several at once come back in the fixed order, deduplicated
    codes = m.check_scope(p, txn(amount_inr=9000, payee_id="PAY999", payee_new=True, ts_ms=T0 + 10**9))
    assert codes == ["MANDATE_EXPIRED", "SCOPE_AMOUNT_EXCEEDED", "SCOPE_TOTAL_EXCEEDED",
                     "SCOPE_PAYEE_NOT_ALLOWED", "SCOPE_NEW_PAYEE_NOT_ALLOWED"]
    assert m.check_scope(None, txn()) == ["MANDATE_MISSING"]


def test_absent_scope_does_not_constrain():
    p = m.verify(token(scopes={}), ISSUER.verify_key)
    assert m.check_scope(p, txn(amount_inr=1e9, payee_id="X", payee_new=True)) == []
    with pytest.raises(ValueError):
        token(scopes={"max_amount": 1})
    with pytest.raises(ValueError):
        token(scopes={"allowed_actions": ["fly"]})


def test_check_scope_accepts_schema_event():
    p = m.verify(token(), ISSUER.verify_key)
    ev = Event(session_id="s", account_id="ACC0001", ts_ms=T0 + 10, type="txn_initiate", page="transfer",
               target="transfer", amount_inr=6000, payee_id="PAY001", payee_new=False, mandate=token())
    assert m.check_scope(p, ev) == ["SCOPE_AMOUNT_EXCEEDED"]


def test_evaluate_never_raises():
    assert m.evaluate(None, ISSUER.verify_key, txn()) == ["MANDATE_MISSING"]
    assert m.evaluate(token(), None, txn()) == ["MANDATE_UNVERIFIABLE"]
    assert m.evaluate("junk", ISSUER.verify_key, txn()) == ["MANDATE_MALFORMED"]
    assert m.evaluate(token(), OTHER.verify_key, txn()) == ["MANDATE_BAD_SIGNATURE"]
    assert m.evaluate(token(), ISSUER.verify_key, txn(amount_inr=6000)) == ["SCOPE_AMOUNT_EXCEEDED"]


def test_every_code_has_plain_text():
    for code, text in m.REASON_TEXT.items():
        assert text and text[0].isupper() and text.endswith(".") and code not in text
        assert m.explain(code) == text
    assert m.explain("NOPE") == "NOPE"


def test_agent_key_is_bound():
    agent = SigningKey(bytes(range(2, 34)))
    p = m.verify(token(agent_key=agent.verify_key), ISSUER.verify_key)
    assert p["agent_key"] == m.public_key_b64(agent)


# ------------------------------------------------------------------ mandate slip (added field mandate_check)
def test_slip_none_without_agent_or_mandate():
    assert m.mandate_slip(None, [], present=False, agent=False) is None


def test_slip_missing_and_rejected():
    s = m.mandate_slip(None, ["MANDATE_MISSING"], present=False, agent=True)
    assert s["status"] == "missing" and s["clauses"][0]["status"] == "fail"
    s = m.mandate_slip(None, ["MANDATE_BAD_SIGNATURE"], error="MANDATE_BAD_SIGNATURE", present=True, agent=True)
    assert s["status"] == "unverified" and s["clauses"][0]["codes"] == ["MANDATE_BAD_SIGNATURE"]


def test_slip_marks_each_clause_from_the_codes():
    payload = m.verify(token(), ISSUER.verify_key)
    before = m.mandate_slip(payload, [], present=True, agent=True, checked=False)
    assert before["status"] == "verified"
    assert {c["id"]: c["status"] for c in before["clauses"]}["signature"] == "pass"
    assert all(c["status"] == "pending" for c in before["clauses"] if c["id"] != "signature")
    ok = m.mandate_slip(payload, m.check_scope(payload, txn()), present=True, agent=True, checked=True)
    assert ok["status"] == "valid" and all(c["status"] == "pass" for c in ok["clauses"])
    codes = m.check_scope(payload, txn(payee_id="PAYX99", payee_new=True, amount_inr=6000.0))
    bad = m.mandate_slip(payload, codes, present=True, agent=True, checked=True)
    by_id = {c["id"]: c for c in bad["clauses"]}
    assert bad["status"] == "violated"
    assert by_id["payees"]["status"] == by_id["new_payee"]["status"] == by_id["amount"]["status"] == "fail"
    assert by_id["amount"]["codes"] == ["SCOPE_AMOUNT_EXCEEDED"] and by_id["mcc"]["status"] == "pass"
    assert by_id["amount"]["label"] == "Up to ₹5,000 per payment"


def test_slip_afa_is_a_step_up_not_a_break():
    payload = m.verify(token(scopes={"profile": "AUTOPAY", "max_amount_inr": 50_000, "allowed_payees": ["MER001"]}), ISSUER.verify_key)
    s = m.mandate_slip(payload, ["AFA_REQUIRED"], present=True, agent=True, checked=True)
    assert s["status"] == "valid" and s["profile_name"] == "UPI AutoPay"
    assert {c["id"]: c["status"] for c in s["clauses"]}["afa"] == "step_up"


def test_inr_indian_grouping():
    assert m._inr_indian(1_00_000) == "₹1,00,000" and m._inr_indian(15000) == "₹15,000"
    assert m._inr_indian(999) == "₹999" and m._inr_indian(12_34_56_789) == "₹12,34,56,789"

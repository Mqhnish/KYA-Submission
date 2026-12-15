"""NPCI-modelled delegation profiles (CIRCLE, AUTOPAY, RESERVE_PAY), rolling windows, revocation, device binding,
validity limits and the AFA step-up, in kya/mandate.py and kya/policy.py."""

import pytest
from nacl.signing import SigningKey

from kya import mandate as m
from kya import policy
from kya.reasons import build_reasons

ISSUER = SigningKey(bytes(range(32)))
T0 = 1_700_000_000_000
DAY = m.DAY_MS
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36"


def payload(scopes, *, iat=T0 - DAY, exp=T0 + 10 * DAY, mid="m-1"):
    tok = m.issue_mandate(ISSUER, "agt_1", "ACC0001", scopes, exp, issued_ms=iat, mandate_id=mid)
    return m.verify(tok, ISSUER.verify_key)


def txn(amount=1000.0, payee="PAY001", target="transfer", mcc=None, ts=T0, **kw):
    d = {"type": "txn_initiate", "target": target, "account_id": "ACC0001", "ts_ms": ts, "amount_inr": amount,
         "payee_id": payee, "payee_new": False, "agent_id": "agt_1", "user_agent": UA}
    if mcc:
        d["mcc"] = mcc
    d.update(kw)
    return d


# ---------------------------------------------------------------- issue-time validation

def test_old_scopes_issue_byte_identical_tokens():
    """Backward compatible: scopes without the new keys give exactly the old payload (no defaults inserted)."""
    scopes = {"max_amount_inr": 2500, "allowed_payees": ["MER004"], "max_txn_count": 2}
    p = payload(scopes)
    assert set(p["scopes"]) == {"max_amount_inr", "allowed_payees", "max_txn_count"}
    assert m.check_scope(p, txn(payee="MER004", target="merchant", amount=100.0)) == []


def test_circle_defaults_and_caps():
    p = payload({"profile": "CIRCLE", "allowed_payees": ["PAY001"]})
    s = p["scopes"]
    assert s["window_ms"] == 30 * DAY and s["window_max_inr"] == 15_000.0 and s["max_validity_ms"] == 5 * m.YEAR_MS
    with pytest.raises(ValueError, match="at most"):
        payload({"profile": "CIRCLE", "window_max_inr": 20_000})
    with pytest.raises(ValueError, match="max_validity_ms"):
        payload({"profile": "CIRCLE"}, iat=T0, exp=T0 + 6 * m.YEAR_MS)


def test_autopay_and_reserve_pay_requirements():
    with pytest.raises(ValueError, match="max_amount_inr"):
        payload({"profile": "AUTOPAY", "allowed_payees": ["MER004"]})
    with pytest.raises(ValueError, match="exactly one payee"):
        payload({"profile": "AUTOPAY", "max_amount_inr": 900, "allowed_payees": ["MER004", "MER001"]})
    s = payload({"profile": "AUTOPAY", "max_amount_inr": 900, "allowed_payees": ["MER004"]})["scopes"]
    assert s["afa_threshold_inr"] == 15_000.0 and s["afa_threshold_by_mcc"]["6300"] == 100_000.0
    assert s["max_validity_ms"] == 30 * m.YEAR_MS
    with pytest.raises(ValueError, match="block_amount_inr"):
        payload({"profile": "RESERVE_PAY", "allowed_payees": ["MER001"]})
    with pytest.raises(ValueError, match="merchant payments only"):
        payload({"profile": "RESERVE_PAY", "block_amount_inr": 5000, "allowed_payees": ["MER001"],
                 "allowed_actions": ["merchant", "transfer"]})


@pytest.mark.parametrize("bad", [
    {"profile": "UPI_LITE"},
    {"window_max_inr": 500},                       # a window cap without a window
    {"window_ms": 0},
    {"window_max_inr": -1, "window_ms": DAY},
    {"afa_threshold_by_mcc": {"54": 100}},
    {"bound_device": ""},
    {"block_amount_inr": float("inf")},
])
def test_bad_profile_scopes_rejected(bad):
    with pytest.raises(ValueError):
        payload(bad)


# ---------------------------------------------------------------- check-time codes

def test_rolling_window_amount_and_count():
    p = payload({"window_ms": 7 * DAY, "window_max_inr": 10_000, "window_max_txn": 3})
    assert m.check_scope(p, txn(2000), window_prior_inr=8000, window_prior_txn=2) == []
    detail = dict(m.check_scope_detailed(p, txn(2500), window_prior_inr=8000, window_prior_txn=2))
    assert list(detail) == ["SCOPE_WINDOW_AMOUNT_EXCEEDED"]
    assert "₹8,000 + this ₹2,500 = ₹10,500, above the ₹10,000 cap" in detail[
        "SCOPE_WINDOW_AMOUNT_EXCEEDED"]
    assert m.check_scope(p, txn(10), window_prior_inr=0, window_prior_txn=3) == ["SCOPE_WINDOW_FREQUENCY_EXCEEDED"]


def test_circle_window_cap_quotes_the_modelled_rule():
    p = payload({"profile": "CIRCLE"})
    (code, text), = m.check_scope_detailed(p, txn(2000), window_prior_inr=14_200)
    assert code == "SCOPE_WINDOW_AMOUNT_EXCEEDED"
    assert text.startswith("Rolling 30-day spend under this mandate ₹14,200 + this ₹2,000")
    assert "modelled on the UPI Circle monthly limit" in text and "compliant" not in text.lower()


def test_profile_cap_applies_even_if_the_token_claims_more():
    """A CIRCLE token signed with a larger cap (a misconfigured issuer) is held to the INR 15,000 cap."""
    body = payload({"profile": "CIRCLE"})
    body["scopes"]["window_max_inr"] = 50_000.0
    assert m.effective_limits(body)["window_max_inr"] == 15_000.0
    assert "SCOPE_WINDOW_AMOUNT_EXCEEDED" in m.check_scope(body, txn(1000), window_prior_inr=14_500)


def test_reserve_pay_block_is_drawn_down():
    p = payload({"profile": "RESERVE_PAY", "block_amount_inr": 5000, "allowed_payees": ["MER001"]})
    pay = dict(payee="MER001", target="merchant", mcc="5411")
    assert m.check_scope(p, txn(1000, **pay), block_used_inr=3500) == []
    (code, text), = m.check_scope_detailed(p, txn(1000, **pay), block_used_inr=4500)
    assert code == "SCOPE_BLOCK_EXHAUSTED" and "Only ₹500 of the ₹5,000" in text
    # without a ledger figure, the session's own prior debits count
    assert m.check_scope(p, txn(1000, **pay), prior_total_inr=4500) == ["SCOPE_BLOCK_EXHAUSTED"]
    assert "SCOPE_ACTION_NOT_ALLOWED" in m.check_scope(p, txn(100, payee="MER001", target="transfer"))


def test_autopay_afa_threshold_by_mcc_and_policy_step_up():
    p = payload({"profile": "AUTOPAY", "max_amount_inr": 200_000, "allowed_payees": ["MER009"]})
    below = txn(14_000, payee="MER009", target="merchant", mcc="4900")
    above = txn(16_000, payee="MER009", target="merchant", mcc="4900")
    insurance = txn(60_000, payee="MER009", target="merchant", mcc="6300")
    assert m.check_scope(p, below) == [] and m.check_scope(p, insurance) == []
    (code, text), = m.check_scope_detailed(p, above)
    assert code == "AFA_REQUIRED"
    assert text == ("₹16,000 is above the ₹15,000 no-AFA threshold for this merchant category; additional "
                    "factor of authentication required (modelled on UPI AutoPay rules)")
    assert m.check_scope(p, txn(120_000, payee="MER009", target="merchant", mcc="6300")) == ["AFA_REQUIRED"]
    # AFA_REQUIRED is not a violation: at least step-up, never hold on its own
    assert policy.hard_rule_floor(["AFA_REQUIRED"]) == ("step_up", ["AFA_REQUIRED"])
    assert policy.decide(0.0, 16_000, ["AFA_REQUIRED"]).action == "step_up"
    assert policy.decide(0.0, 16_000, ["AFA_REQUIRED", "SCOPE_PAYEE_NOT_ALLOWED"]).action == "hold"
    assert policy.decide(0.99, 16_000, ["AFA_REQUIRED"]).action == "block"  # the floor never lowers an action


def test_custom_afa_threshold_on_any_mandate():
    p = payload({"afa_threshold_inr": 5000, "afa_threshold_by_mcc": {"5411": 2000}})
    assert m.check_scope(p, txn(4000)) == []
    assert m.check_scope(p, txn(2500, payee="MER001", target="merchant", mcc="5411")) == ["AFA_REQUIRED"]


def test_revocation():
    p = payload({"profile": "CIRCLE"})
    assert m.check_scope(p, txn(ts=T0), revoked_at_ms=T0 + 1) == []
    assert m.check_scope(p, txn(ts=T0), revoked_at_ms=T0) == ["MANDATE_REVOKED"]
    assert m.check_scope(p, txn(ts=T0), revoked_at_ms=T0 - DAY) == ["MANDATE_REVOKED"]
    assert policy.hard_rule_floor(["MANDATE_REVOKED"])[0] == "hold"


def test_device_binding():
    p = payload({"profile": "CIRCLE", "bound_device": m.device_id(UA)})
    assert m.check_scope(p, txn()) == []
    assert m.check_scope(p, txn(user_agent="python-requests/2.32.3")) == ["MANDATE_DEVICE_MISMATCH"]
    no_ua = txn()
    del no_ua["user_agent"]
    assert m.check_scope(p, no_ua) == ["MANDATE_DEVICE_MISMATCH"]  # fail safe
    assert len(m.device_id(UA)) == 16 and m.device_id(UA) == m.device_id(UA)


def test_validity_and_unknown_scope_on_tokens_the_issuer_did_not_police():
    body = payload({"profile": "CIRCLE"})
    body["exp_ms"] = body["iat_ms"] + 6 * m.YEAR_MS
    body["scopes"]["spend_on_weekends_only"] = True
    codes = m.check_scope(body, txn())
    assert codes == ["MANDATE_VALIDITY_EXCEEDED", "MANDATE_UNKNOWN_SCOPE"]
    assert "limit modelled on UPI Circle" in dict(m.check_scope_detailed(body, txn()))["MANDATE_VALIDITY_EXCEEDED"]


def test_evaluate_passes_ledger_counters_through():
    tok = m.issue_mandate(ISSUER, "agt_1", "ACC0001", {"profile": "CIRCLE"}, T0 + DAY, issued_ms=T0 - DAY,
                          mandate_id="m-2")
    assert m.evaluate(tok, ISSUER.verify_key, txn(2000), window_prior_inr=14_000) == ["SCOPE_WINDOW_AMOUNT_EXCEEDED"]
    assert m.evaluate(tok, ISSUER.verify_key, txn(2000), revoked_at_ms=T0 - 5) == ["MANDATE_REVOKED"]


def test_every_new_code_has_text_and_the_policy_holds_violations():
    new = ["MANDATE_REVOKED", "MANDATE_DEVICE_MISMATCH", "MANDATE_VALIDITY_EXCEEDED", "MANDATE_UNKNOWN_SCOPE",
           "SCOPE_WINDOW_AMOUNT_EXCEEDED", "SCOPE_WINDOW_FREQUENCY_EXCEEDED", "SCOPE_BLOCK_EXHAUSTED"]
    for code in new + ["AFA_REQUIRED"]:
        assert code in m.REASON_TEXT and len(m.explain(code)) > 30
        assert "_" not in m.explain(code)
    for code in new:
        assert policy.hard_rule_floor([code])[0] == "hold"
    assert m.sort_codes(["AFA_REQUIRED"] + new[::-1]) == new + ["AFA_REQUIRED"]


def test_rule_reason_survives_reason_ranking():
    p = payload({"profile": "AUTOPAY", "max_amount_inr": 50_000, "allowed_payees": ["MER009"]})
    text = dict(m.check_scope_detailed(p, txn(16_000, payee="MER009", target="merchant", mcc="4900")))["AFA_REQUIRED"]
    out = build_reasons({}, rule_reasons=[text], action="step_up")
    assert out[0] == text

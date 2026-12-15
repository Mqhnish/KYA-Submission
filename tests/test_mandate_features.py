"""Mandate ledger bookkeeping and the mandate-use features defined in report/DEV-SELECTION.md (kya/features.py)."""

import math

import pytest
from nacl.signing import SigningKey

from kya import features as F
from kya.features import MISSING, AccountHistory, MandateLedger, SessionState
from kya.mandate import DAY_MS, device_id, issue_mandate

ISSUER = SigningKey(bytes(range(32)))
T0 = 1_700_000_000_000
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/152.0.0.0 Safari/537.36"
NEW = ("mandate_cap_utilisation", "mandate_near_cap_share", "mandate_window_velocity", "mandate_expiry_left_frac",
       "mandate_first_payee_txns")


def tok(scopes, *, iat=T0 - 10 * DAY_MS, exp=T0 + 10 * DAY_MS, mid="m-1", agent="agt_1"):
    return issue_mandate(ISSUER, agent, "ACC0001", scopes, exp, issued_ms=iat, mandate_id=mid)


def pay(t, amount, payee="PAY001A", token=None, target="transfer", mcc=None, payee_new=False, ua=UA):
    d = {"session_id": "s1", "account_id": "ACC0001", "ts_ms": T0 + t, "type": "txn_initiate", "page": "api",
         "target": target, "amount_inr": float(amount), "payee_id": payee, "payee_new": payee_new,
         "agent_id": "agt_1", "source": "server", "user_agent": ua, "txn_id": f"t{t}"}
    if mcc:
        d["mcc"] = mcc
    if token:
        d["mandate"] = token
    return d


def run(events, **kw):
    st = SessionState(mandate_key=ISSUER.verify_key, **kw)
    for e in events:
        st.update(e)
    return st, st.features()


def ledger(*rows, mid="m-1", revoked=None):
    return MandateLedger.from_records({mid: {"debits": [{"ts_ms": T0 + t, "amount_inr": a, "payee_id": p}
                                                        for t, a, p in rows], "revoked_ms": revoked}})


def test_new_features_are_in_the_mandate_group_and_described():
    names = F.feature_names()
    assert names[-5:] == list(NEW)
    assert set(NEW) <= set(F.FEATURE_GROUPS["mandate"])
    from kya.model import FEATURE_TEXT
    for n in NEW:
        assert n in FEATURE_TEXT and len(F.describe(n)) > 20


def test_missing_without_a_mandate():
    _, f = run([pay(0, 500)])
    assert [f[n] for n in NEW] == [MISSING, MISSING, MISSING, MISSING, 0.0]


def test_ledger_from_records_and_window():
    led = ledger((-40 * DAY_MS, 1000, "PAY001A"), (-5 * DAY_MS, 2000, "PAY001B"), (-DAY_MS // 2, 300, "PAY001B"),
                 revoked=T0 + 5)
    assert led.total("m-1") == 3300 and led.total("nope") == 0
    assert led.window("m-1", T0, 30 * DAY_MS) == (2300.0, 2)
    assert led.window("m-1", T0, DAY_MS) == (300.0, 1)
    assert led.revoked == {"m-1": T0 + 5} and led.paid_payees == {"PAY001A", "PAY001B"}


def test_circle_window_counts_ledger_and_session_and_quotes_numbers():
    t = tok({"profile": "CIRCLE"})
    led = ledger((-20 * DAY_MS, 9000, "PAY001A"), (-40 * DAY_MS, 9000, "PAY001A"))  # the older one is outside
    st, f = run([pay(0, 3000, token=t), pay(60_000, 2500, token=t)], ledger=led)
    assert st.reason_codes() == []  # 9,000 + 3,000 + 2,500 = 14,500 stays under INR 15,000
    assert f["mandate_valid"] == 1.0
    st, f = run([pay(0, 3000, token=t), pay(60_000, 3500, token=t)], ledger=led)
    assert st.reason_codes() == ["SCOPE_WINDOW_AMOUNT_EXCEEDED"]
    assert st.reason_details()["SCOPE_WINDOW_AMOUNT_EXCEEDED"].startswith(
        "Rolling 30-day spend under this mandate \u20b912,000 + this \u20b93,500 = \u20b915,500, above the "
        "\u20b915,000 cap (modelled on the UPI Circle monthly limit")
    assert f["mandate_valid"] == 1.0 and f["mandate_scope_violations"] == 1.0  # a scope breach, not an envelope one


def test_within_cap_has_no_codes_and_utilisation_is_measured():
    t = tok({"profile": "CIRCLE", "window_max_inr": 10_000})
    led = ledger((-3 * DAY_MS, 4000, "PAY001A"))
    st, f = run([pay(0, 1000, token=t), pay(30_000, 4500, token=t)], ledger=led)
    assert st.reason_codes() == []
    assert f["mandate_cap_utilisation"] == pytest.approx(0.95)  # (4,000 + 1,000 + 4,500) / 10,000
    # trailing day: 1,000 + 4,500 against the even pace 10,000 / 30 per day
    assert f["mandate_window_velocity"] == pytest.approx(5500 / (10_000 / 30))


def test_window_frequency_across_sessions():
    t = tok({"profile": "AUTOPAY", "max_amount_inr": 999, "allowed_payees": ["MER004"], "window_ms": 30 * DAY_MS,
             "window_max_txn": 1})
    m = dict(payee="MER004", target="merchant", mcc="4900")
    st, _ = run([pay(0, 999, token=t, **m)], ledger=ledger((-31 * DAY_MS, 999, "MER004")))
    assert st.reason_codes() == []
    st, f = run([pay(0, 999, token=t, **m)], ledger=ledger((-3 * DAY_MS, 999, "MER004")))
    assert st.reason_codes() == ["SCOPE_WINDOW_FREQUENCY_EXCEEDED"]
    assert "payment 2 in 30 days" in st.reason_details()["SCOPE_WINDOW_FREQUENCY_EXCEEDED"]
    assert f["mandate_near_cap_share"] == 1.0  # a fixed-amount AutoPay debit sits at its cap


def test_reserve_pay_block_uses_the_ledger():
    t = tok({"profile": "RESERVE_PAY", "block_amount_inr": 5000, "allowed_payees": ["MER001"]})
    m = dict(payee="MER001", target="merchant", mcc="5411")
    st, f = run([pay(0, 1000, token=t, **m)], ledger=ledger((-DAY_MS, 3000, "MER001")))
    assert st.reason_codes() == [] and f["mandate_cap_utilisation"] == pytest.approx(0.8)
    st, _ = run([pay(0, 1000, token=t, **m), pay(10_000, 1500, token=t, **m)],
                ledger=ledger((-DAY_MS, 3000, "MER001")))
    assert st.reason_codes() == ["SCOPE_BLOCK_EXHAUSTED"]


def test_revocation_from_the_ledger():
    t = tok({"profile": "CIRCLE"})
    st, f = run([pay(0, 100, token=t)], ledger=ledger(revoked=T0 - 1))
    assert st.reason_codes() == ["MANDATE_REVOKED"] and f["mandate_valid"] == 0.0
    st, _ = run([pay(0, 100, token=t)], ledger=ledger(revoked=T0 + DAY_MS))
    assert st.reason_codes() == []


def test_device_binding_in_a_session():
    t = tok({"profile": "CIRCLE", "bound_device": device_id(UA)})
    st, _ = run([pay(0, 100, token=t)])
    assert st.reason_codes() == []
    st, f = run([pay(0, 100, token=t, ua="python-httpx/0.28.1")])
    assert st.reason_codes() == ["MANDATE_DEVICE_MISMATCH"] and f["mandate_valid"] == 0.0


def test_near_cap_share_and_expiry_left():
    t = tok({"max_amount_inr": 3000}, iat=T0 - 9 * DAY_MS, exp=T0 + DAY_MS)
    _, f = run([pay(0, 2900, token=t), pay(1000, 2700, token=t), pay(2000, 1000, token=t)])
    assert f["mandate_near_cap_share"] == pytest.approx(2 / 3)  # 2,900 and 2,700 are >= 90% of 3,000
    assert f["mandate_expiry_left_frac"] == pytest.approx((DAY_MS - 2000) / (10 * DAY_MS))
    assert f["mandate_cap_utilisation"] == MISSING and f["mandate_window_velocity"] == MISSING


def test_first_payment_to_an_allow_listed_payee():
    t = tok({"allowed_payees": ["PAY001A", "PAY777X", "MER002"], "allow_new_payee": True})
    hist = AccountHistory.from_transactions([500, 800], payees=["PAY001A", "PAY777X"], paid_payees=["PAY001A"])
    # PAY777X is saved but never paid; MER002 never used; PAY001A paid before; a repeat counts once
    evs = [pay(0, 100, "PAY001A", token=t), pay(1, 100, "PAY777X", token=t), pay(2, 100, "PAY777X", token=t),
           pay(3, 100, "MER002", token=t, target="merchant", mcc="5732")]
    _, f = run(evs, history=hist)
    assert f["mandate_first_payee_txns"] == 2.0
    # a payee paid under an earlier debit of any mandate is known
    led = MandateLedger.from_records({"m-0": {"debits": [{"ts_ms": T0 - DAY_MS, "amount_inr": 1, "payee_id": "MER002"}]}})
    _, f = run(evs, history=hist, ledger=led)
    assert f["mandate_first_payee_txns"] == 1.0
    # without history or ledger, the event's payee_new flag and session memory decide
    _, f = run([pay(0, 100, "PAY001A", token=t, payee_new=True)])
    assert f["mandate_first_payee_txns"] == 1.0


def test_old_tokens_without_profiles_behave_as_before():
    t = tok({"max_amount_inr": 2000, "max_total_inr": 3000, "max_txn_count": 2, "allowed_payees": ["PAY001A"]})
    st, f = run([pay(0, 1500, token=t), pay(1, 1000, token=t)], ledger=ledger((-DAY_MS, 99_999, "PAY001A")))
    assert st.reason_codes() == [] and f["mandate_valid"] == 1.0
    assert f["mandate_cap_utilisation"] == pytest.approx(2500 / 3000)  # session total only; ledger ignored
    assert f["mandate_window_velocity"] == MISSING


def test_incremental_equals_batch_with_ledger():
    t = tok({"profile": "CIRCLE"})
    led = ledger((-DAY_MS, 7000, "PAY001A"))
    evs = [pay(0, 3000, token=t), pay(5000, 4000, token=t), pay(9000, 1500, token=t)]
    st = SessionState(mandate_key=ISSUER.verify_key, ledger=led)
    for e in evs:
        st.update(e)
    assert st.features() == F.extract(evs, mandate_key=ISSUER.verify_key, ledger=led)
    assert all(math.isfinite(v) for v in st.features().values())


def test_mandate_headroom_is_the_tightest_remaining_limit():
    t = tok({"max_amount_inr": 14_500, "max_total_inr": 12_000})
    st, _ = run([pay(0, 6_500, token=t)])
    amount, head, label = st.mandate_headroom
    assert amount == 6_500 and head == 12_000 and "per-session" in label
    st, _ = run([pay(0, 6_500, token=t), pay(60_000, 2_000, token=t)])
    assert st.mandate_headroom[:2] == (2_000, 5_500)  # 12,000 minus the 6,500 already paid
    st, _ = run([pay(0, 500)])
    assert st.mandate_headroom is None  # no mandate, nothing to cap

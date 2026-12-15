"""Per-mandate session counters (remediation F06): which payments count toward a mandate's per-session limits.

max_total_inr and max_txn_count are per-session scopes (docs/SCHEMA.md). With counter_scope="mandate" only earlier
payments under the same mandate count; "session" (the default until an integration decision changes it) keeps the
original behaviour, in which every mandate payment in the session counts.
"""
import json

import pytest

from kya import features as F
from kya.features import SessionState, mandate_ref
from kya.mandate import b64e

from test_features import AGENT, ISSUER, T0, ev, mandate, registry

CAP_100 = {"max_amount_inr": 2000, "max_total_inr": 100}


def tok(mid, **scopes):
    return mandate(mandate_id=mid, scopes={**CAP_100, **scopes})


def txn(t, token, amount, payee="P1"):
    return ev(t, "txn_initiate", "api", target="transfer", amount_inr=amount, payee_id=payee, payee_new=False,
              mandate=token, agent_id="shop-1", account_id="ACC0001")


def state(scope, events):
    st = SessionState(mandate_key=ISSUER.verify_key, registry=registry(), counter_scope=scope)
    for e in events:
        st.update(e)
    return st


def unsigned_id_token(**overrides):
    """A correctly signed token whose payload has no usable mandate_id (issue_mandate always sets one)."""
    payload = {"v": 1, "agent_id": "shop-1", "account_id": "ACC0001", "iat_ms": T0, "exp_ms": T0 + 60_000,
               "scopes": dict(CAP_100), "agent_key": b64e(bytes(AGENT.verify_key))}
    payload.update(overrides)
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return b64e(body) + "." + b64e(ISSUER.sign(body).signature)


def test_default_scope_is_mandate_and_validated():
    assert F.MANDATE_COUNTER_SCOPE == "mandate"
    assert SessionState().counter_scope == "mandate"
    with pytest.raises(ValueError):
        SessionState(counter_scope="account")


def test_independent_tokens_keep_separate_allowances():
    # the plan's reproduction: two tokens allowing Rs 100 each, one Rs 60 payment under each
    a, b = tok("m1"), tok("m2")
    events = [txn(10, a, 60), txn(20, b, 60)]
    st = state("mandate", events)
    assert st.reason_codes() == [] and st.features()["mandate_scope_violations"] == 0
    assert st.m_txns == {"m1": 1, "m2": 1} and st.m_totals == {"m1": 60.0, "m2": 60.0}
    assert st.features()["mandate_cap_utilisation"] == pytest.approx(0.6)
    assert st.mandate_headroom == (60.0, 100.0, "what is left of the mandate's per-session limit")
    # the original behaviour shares one allowance across tokens
    legacy = state("session", events)
    assert legacy.reason_codes() == ["SCOPE_TOTAL_EXCEEDED"]
    assert legacy.features()["mandate_cap_utilisation"] == pytest.approx(1.2)


@pytest.mark.parametrize("scope", F.MANDATE_COUNTER_SCOPES)
def test_successive_payments_under_one_token_consume_its_allowance(scope):
    a = tok("m1", max_txn_count=2)
    st = state(scope, [txn(10, a, 60), txn(20, a, 30)])
    assert st.reason_codes() == []
    assert st.mandate_headroom == (30.0, 40.0, "what is left of the mandate's per-session limit")
    st.update(txn(30, a, 20))
    assert st.reason_codes() == ["SCOPE_TOTAL_EXCEEDED", "SCOPE_FREQUENCY_EXCEEDED"]
    assert st.features()["mandate_scope_violations"] == 2
    assert st.reason_sources() == {"SCOPE_TOTAL_EXCEEDED": ["m1"], "SCOPE_FREQUENCY_EXCEEDED": ["m1"]}


def test_switching_tokens_resumes_each_mandate_counter():
    a, b = tok("m1"), tok("m2", max_txn_count=1)
    st = state("mandate", [txn(10, a, 60), txn(20, b, 60), txn(30, a, 30)])
    assert st.reason_codes() == [] and st.m_txns == {"m1": 2, "m2": 1}
    assert st.mandate_headroom == (30.0, 40.0, "what is left of the mandate's per-session limit")
    # a payment carrying no token stays under the last valid one (m1)
    st.update(ev(40, "txn_initiate", "api", target="transfer", amount_inr=20, payee_id="P1", payee_new=False,
                 agent_id="shop-1", account_id="ACC0001"))
    assert st.reason_codes() == ["SCOPE_TOTAL_EXCEEDED"] and st.reason_sources() == {"SCOPE_TOTAL_EXCEEDED": ["m1"]}
    st.update(txn(50, b, 10))  # m2's second payment breaks its own count limit
    assert st.reason_sources()["SCOPE_FREQUENCY_EXCEEDED"] == ["m2"]
    assert st.features()["mandate_scope_violations"] == 2


def test_invalid_token_does_not_consume_or_reset_an_allowance():
    a = tok("m1")
    forged = a[:-4] + ("AAAA" if not a.endswith("AAAA") else "BBBB")
    st = state("mandate", [txn(10, a, 60), txn(20, forged, 60)])
    assert "MANDATE_BAD_SIGNATURE" in st.reason_codes() and st.mandate_ref is None
    assert st.m_totals == {"m1": 60.0} and st.features()["mandate_valid"] == 0
    st.update(txn(30, a, 30))
    assert st.mandate_ref == "m1" and st.m_totals == {"m1": 90.0}
    assert "SCOPE_TOTAL_EXCEEDED" not in st.reason_codes()
    st.update(txn(40, a, 20))
    assert "SCOPE_TOTAL_EXCEEDED" in st.reason_codes()
    assert st.reason_sources() == {"SCOPE_TOTAL_EXCEEDED": ["m1"]}  # the envelope error has no mandate


def test_reused_mandate_id_shares_one_allowance_under_each_tokens_own_scopes():
    first = tok("m1")                          # Rs 100 per session
    reissued = tok("m1", max_total_inr=150)    # same mandate_id, different signed scopes
    assert first != reissued
    st = state("mandate", [txn(10, first, 60), txn(20, reissued, 60)])
    assert st.reason_codes() == [] and st.m_totals == {"m1": 120.0}  # 120 <= 150 under the re-issued scopes
    st.update(txn(30, reissued, 40))
    assert st.reason_codes() == ["SCOPE_TOTAL_EXCEEDED"]
    st.update(txn(40, first, 1))               # 161 > 100 under the first token's scopes
    assert st.reason_sources() == {"SCOPE_TOTAL_EXCEEDED": ["m1"]}


@pytest.mark.parametrize("missing", [{}, {"mandate_id": ""}, {"mandate_id": 7}])
def test_payload_without_a_usable_mandate_id_is_its_own_mandate(missing):
    a, b = unsigned_id_token(**missing), unsigned_id_token(**missing, exp_ms=T0 + 59_000)
    assert a != b
    ra, rb = mandate_ref({**missing}, a), mandate_ref({**missing}, b)
    assert ra.startswith("token:") and ra != rb and ra == mandate_ref({}, a)
    st = state("mandate", [txn(10, a, 60), txn(20, b, 60)])
    assert st.reason_codes() == [] and st.m_totals == {ra: 60.0, rb: 60.0}
    st.update(txn(30, a, 50))
    assert st.reason_codes() == ["SCOPE_TOTAL_EXCEEDED"] and st.reason_sources() == {"SCOPE_TOTAL_EXCEEDED": [ra]}


def test_window_limits_stay_keyed_by_mandate_id_in_both_scopes():
    win = {"max_amount_inr": 2000, "window_ms": 86_400_000, "window_max_inr": 100}
    a, b = mandate(mandate_id="w1", scopes=win), mandate(mandate_id="w2", scopes=win)
    for scope in F.MANDATE_COUNTER_SCOPES:
        st = state(scope, [txn(10, a, 60), txn(20, b, 60)])
        assert "SCOPE_WINDOW_AMOUNT_EXCEEDED" not in st.reason_codes()
        st.update(txn(30, a, 50))
        assert "SCOPE_WINDOW_AMOUNT_EXCEEDED" in st.reason_codes()


def test_single_mandate_sessions_are_identical_in_both_scopes():
    a = tok("m1", max_txn_count=3)
    events = [txn(10, a, 40), txn(20, a, 50), txn(30, a, 20), txn(40, a, 5)]
    s, m = state("session", events), state("mandate", events)
    assert s.features() == m.features() and s.reason_codes() == m.reason_codes()
    assert s.reason_details() == m.reason_details() and s.mandate_headroom == m.mandate_headroom

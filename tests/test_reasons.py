import itertools
import re

import pytest

from kya.policy import ACTIONS
from kya.reasons import (
    DEFAULT_ALLOW_REASON,
    DEFAULT_ALLOW_REASON_AGENT,
    FALLBACK_RISK_REASON,
    MANDATE_OK_TEXT,
    MANDATE_TEXT,
    build_reasons,
    describe,
    mandate_reason,
)

DESC = {
    "ks_flight_cv": ("Typing rhythm is far more regular than any human session", "Typing rhythm looks human"),
    "iat_log_std": "Pauses between actions are machine-like",
    "amount_z": "Payment is {value} times larger than usual for this customer",
    "payee_new_velocity": "Several new payees added in a short time",
    "path_entropy": ("Moves through the site in a scripted order", "Navigation looks like normal browsing"),
    "api_ui_ratio": "Calls the bank's API without using the pages",
}


def _no_jargon(reasons, feature_names):
    for r in reasons:
        assert r and r[0].isupper()
        assert not any(f in r for f in feature_names), r
        assert not re.search(r"\b[A-Z]+_[A-Z_]+\b", r), r  # no raw codes
        assert "_" not in r, r


def test_ranked_by_impact_and_capped():
    contrib = {
        "iat_log_std": 0.4,
        "ks_flight_cv": 1.2,
        "amount_z": 0.9,
        "payee_new_velocity": 0.6,
        "path_entropy": 0.3,
        "api_ui_ratio": 0.2,
    }
    r = build_reasons(contrib, DESC, action="block", values={"amount_z": 12.0})
    assert len(r) == 5
    assert r == [
        "Typing rhythm is far more regular than any human session",
        "Payment is 12 times larger than usual for this customer",
        "Several new payees added in a short time",
        "Pauses between actions are machine-like",
        "Moves through the site in a scripted order",
    ]
    _no_jargon(r, contrib)


def test_mandate_and_rule_reasons_come_first():
    r = build_reasons(
        {"ks_flight_cv": 2.0},
        DESC,
        mandate_codes=["MANDATE_PAYEE_NOT_ALLOWED", "MANDATE_AMOUNT_EXCEEDED"],
        rule_reasons=["Browser reports that it is automated"],
        action="hold",
    )
    assert r[:3] == [
        MANDATE_TEXT["MANDATE_PAYEE_NOT_ALLOWED"],
        MANDATE_TEXT["MANDATE_AMOUNT_EXCEEDED"],
        "Browser reports that it is automated",
    ]
    assert r[3] == DESC["ks_flight_cv"][0]


def test_mandate_reasons_survive_the_cap():
    codes = ["MANDATE_SIGNATURE_INVALID", "MANDATE_EXPIRED", "MANDATE_MCC_NOT_ALLOWED"]
    contrib = {f: 1.0 + i for i, f in enumerate(DESC)}
    r = build_reasons(contrib, DESC, mandate_codes=codes, action="block")
    assert len(r) == 5
    assert r[:3] == [MANDATE_TEXT[c] for c in codes]


def test_allow_always_has_a_reason():
    assert build_reasons(action="allow") == [DEFAULT_ALLOW_REASON]
    assert build_reasons() == [DEFAULT_ALLOW_REASON]
    assert build_reasons({"ks_flight_cv": 0.01}, DESC, action="allow") == [DEFAULT_ALLOW_REASON]
    assert build_reasons(action="allow", agent_class="llm_agent") == [DEFAULT_ALLOW_REASON_AGENT]


def test_allow_lists_safe_signals_and_verified_mandate():
    r = build_reasons(
        {"ks_flight_cv": -0.8, "path_entropy": -0.3},
        DESC,
        mandate_codes=["MANDATE_OK"],
        action="allow",
        agent_class="llm_agent",
    )
    assert r == [
        DEFAULT_ALLOW_REASON_AGENT,
        MANDATE_OK_TEXT["MANDATE_OK"],
        "Typing rhythm looks human",
        "Navigation looks like normal browsing",
    ]


def test_non_allow_without_readable_signal_uses_fallback():
    assert build_reasons({}, action="step_up") == [FALLBACK_RISK_REASON]
    assert build_reasons({"zz_q17": 3.0}, action="block") == [FALLBACK_RISK_REASON]  # no description, no topic


def test_undescribed_features_get_plain_topic_not_name():
    r = build_reasons({"ks_hold_mean": 0.7, "webdriver_flag": 0.5}, {}, action="block")
    assert r == ["Unusual typing rhythm", "Browser reports that it is automated"]
    _no_jargon(r, ["ks_hold_mean", "webdriver_flag"])


def test_describe_directions():
    assert describe("iat_log_std", 0.5, DESC) == DESC["iat_log_std"]
    assert describe("iat_log_std", -0.5, DESC) is None  # single text only says the risk direction
    assert describe("ks_flight_cv", -0.5, DESC) == "Typing rhythm looks human"
    # template without a value falls back to the generic topic phrase
    assert describe("amount_z", 1.0, DESC) == "Unusual payment amount compared with this customer's history"
    assert describe("amount_z", 1.0, DESC, {"amount_z": 3}) == "Payment is 3 times larger than usual for this customer"
    assert describe("threshold_x", 1.0) is None  # "hold" inside another word is not a typing feature
    assert describe("amount_zscore", -1.0) == "Normal payment amount compared with this customer's history"


def test_unknown_mandate_code_is_humanised():
    assert mandate_reason("MANDATE_GEO_FENCE_BROKEN") == "Mandate check failed: geo fence broken"
    r = build_reasons(mandate_codes=["MANDATE_GEO_FENCE_BROKEN", "MANDATE_GEO_FENCE_BROKEN"], action="hold")
    assert r == ["Mandate check failed: geo fence broken"]


def test_every_decision_has_reasons():
    contribs = [{}, {"ks_flight_cv": 0.9}, {"ks_flight_cv": -0.9}, {"zz": 5.0}, {"iat_log_std": 0.01}]
    codes = [[], ["MANDATE_OK"], ["MANDATE_AMOUNT_EXCEEDED"], ["MANDATE_SIGNATURE_INVALID"]]
    classes = [None, "human", "scripted_bot", "llm_agent"]
    for c, m, a, k in itertools.product(contribs, codes, (None, *ACTIONS), classes):
        r = build_reasons(c, DESC, mandate_codes=m, action=a, agent_class=k)
        assert 1 <= len(r) <= 5
        assert all(isinstance(s, str) and s.strip() for s in r)
        assert len(r) == len(set(r))


def test_max_reasons_validation():
    with pytest.raises(ValueError):
        build_reasons(max_reasons=0)
    assert len(build_reasons({f: 1.0 for f in DESC}, DESC, action="block", max_reasons=2)) == 2

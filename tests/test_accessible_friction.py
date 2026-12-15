"""Accessibility-safe friction (kya/policy.py cadence_only, the step_up cap, review_queue) and its reason text in
kya/model.py. Rule and adoption criteria: report/DEV-SELECTION.md, "Accessibility-safe friction"."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from kya import policy
from kya import model as km
from kya.features import feature_names
from kya_fixtures import small_model

NAMES = feature_names()


def clean(**over) -> dict[str, float]:
    """Features of a session with a known payee, a usual amount, history, no mandate and no automation signal."""
    f = {n: 0.0 for n in NAMES}
    f.update(txn_count=1, has_history=1, amount_z_max=0.5, distinct_user_agents=1, untrusted_event_ratio=0.0,
             agent_provenance_issues=-1, agent_reputation=-1)
    f.update(over)
    return f


def test_clean_session_is_cadence_only():
    assert policy.cadence_only(clean())
    assert policy.cadence_only(clean(untrusted_event_ratio=-1))  # unknown is not evidence
    assert policy.cadence_only(clean(txn_count=0, has_history=0))  # no payment yet: no transaction risk
    # a valid mandate from a declared agent, inside every limit, is not mandate risk
    assert policy.cadence_only(clean(agent_declared=1, mandate_present=1, mandate_valid=1), ["MANDATE_VALID"])


@pytest.mark.parametrize("over, codes", [
    (dict(new_payee_txns=1), ()),
    (dict(novel_mcc_txns=1), ()),
    (dict(amount_z_max=2.0), ()),
    (dict(has_history=0), ()),
    (dict(mandate_scope_violations=1), ()),
    (dict(agent_provenance_issues=1), ()),
    (dict(mandate_first_payee_txns=1), ()),
    (dict(agent_declared=1), ("MANDATE_MISSING",)),  # an agent without a valid mandate
    (dict(mandate_present=1, mandate_valid=0), ()),
    ({}, ("SCOPE_AMOUNT_EXCEEDED",)),
    ({}, ("AFA_REQUIRED",)),
    ({}, ("MANDATE_BAD_SIGNATURE",)),
    (dict(webdriver_flag=1), ()),
    (dict(script_user_agent=1), ()),
    (dict(ua_hints_mismatch=1), ()),
    (dict(ua_client_server_mismatch=1), ()),
    (dict(viewport_anomaly=1), ()),
    (dict(headless_hints=2), ()),
    (dict(untrusted_event_ratio=0.3), ()),
    (dict(api_calls_without_page_view=1), ()),
    (dict(distinct_user_agents=2), ()),
])
def test_any_other_risk_rules_cadence_only_out(over, codes):
    assert not policy.cadence_only(clean(**over), codes)


def test_cap_lowers_hold_and_block_to_step_up_only_when_on():
    f = clean()
    off = policy.decide(0.95, 50_000, [], features=f, accessible_friction=False)
    on = policy.decide(0.95, 50_000, [], features=f, accessible_friction=True)
    assert off.action == "block" and off.review_queue and off.cadence_only and not off.friction_capped
    assert on.action == "step_up" and on.friction_capped and not on.review_queue
    assert on.model_action == "block" and on.overridden_by == []
    held = policy.decide(0.5, 50_000, [], features=f, accessible_friction=True)
    assert policy.decide(0.5, 50_000, [], features=f, accessible_friction=False).action == "hold"
    assert held.action == "step_up" and held.friction_capped


def test_cap_never_touches_a_session_with_other_risk():
    for over, codes in [(dict(new_payee_txns=1), []), ({}, ["SCOPE_PAYEE_NOT_ALLOWED"]), (dict(webdriver_flag=1), [])]:
        d = policy.decide(0.95, 50_000, codes, features=clean(**over), accessible_friction=True)
        assert d.action in ("hold", "block") and not d.friction_capped and d.review_queue


def test_default_follows_the_module_flag(monkeypatch):
    monkeypatch.setattr(policy, "ACCESSIBLE_FRICTION", True)
    assert policy.decide(0.95, 50_000, [], features=clean()).action == "step_up"
    monkeypatch.setattr(policy, "ACCESSIBLE_FRICTION", False)
    assert policy.decide(0.95, 50_000, [], features=clean()).action == "block"
    # without features nothing is cadence-only, so the rule cannot apply
    monkeypatch.setattr(policy, "ACCESSIBLE_FRICTION", True)
    assert policy.decide(0.95, 50_000, []).action == "block"


def test_invariant_over_a_grid():
    """On: a cadence-only session never ends above step_up; every other action is unchanged, so no allow appears or
    disappears (fraud allowed and legitimate non-allow cannot rise)."""
    variants = [(clean(), []), (clean(new_payee_txns=1), []), (clean(webdriver_flag=1), []),
                (clean(), ["AFA_REQUIRED"]), (clean(), ["SCOPE_TOTAL_EXCEEDED"]), (clean(txn_count=0), [])]
    for p, amount, (f, codes) in itertools.product(np.linspace(0.001, 0.999, 37), (0, 300, 5_000, 80_000), variants):
        off = policy.decide(float(p), amount, codes, features=f, accessible_friction=False)
        on = policy.decide(float(p), amount, codes, features=f, accessible_friction=True)
        if policy.cadence_only(f, codes):
            assert policy.SEVERITY[on.action] <= policy.SEVERITY["step_up"]
            assert on.action == policy.max_action("allow", min(off.action, "step_up", key=policy.SEVERITY.get))
        else:
            assert on.action == off.action
        assert (on.action == "allow") == (off.action == "allow")


def test_review_queue():
    assert policy.review_queue("hold") and policy.review_queue("block")
    assert not policy.review_queue("block", ["MANDATE_BAD_SIGNATURE"])  # a forged token leaves nothing to review
    assert not policy.review_queue("allow") and not policy.review_queue("step_up")
    assert policy.decide(0.0, 100, ["SCOPE_PAYEE_NOT_ALLOWED"]).review_queue


# ----------------------------------------------------------------------------------------------- scorer
@pytest.fixture(scope="module")
def m():
    return small_model()


def _forced(m, monkeypatch, p_fraud: float):
    real = m.predict_one

    def fake(x_all):
        out = real(x_all)
        out["p_fraud"] = p_fraud
        return out

    monkeypatch.setattr(m, "predict_one", fake)


def _x(**over) -> np.ndarray:
    f = clean(**over)
    return np.array([f[n] for n in NAMES], dtype=float)


def test_scorer_caps_and_names_the_accessible_step_up(m, monkeypatch):
    _forced(m, monkeypatch, 0.95)
    monkeypatch.setattr(m, "accessible_friction", True, raising=False)
    out = m.decide(_x(), 50_000.0, [])
    assert out["action"] == "step_up" and out["friction_capped"] and out["review_queue"] is False
    assert out["trust_score"] <= 70
    assert out["reasons"][-1] == km.ACCESSIBLE_STEP_UP_TEXT and km.STEP_UP_MARK in km.ACCESSIBLE_STEP_UP_TEXT
    assert km.STEP_UP_TEXT not in out["reasons"]
    assert any("only evidence is how the session was operated" in r and "blocked" in r for r in out["reasons"])
    assert 1 <= len(out["reasons"]) <= 5


def test_scorer_off_keeps_the_old_decision(m, monkeypatch):
    _forced(m, monkeypatch, 0.95)
    monkeypatch.setattr(m, "accessible_friction", False, raising=False)
    out = m.decide(_x(), 50_000.0, [])
    assert out["action"] == "block" and out["review_queue"] is True and not out["friction_capped"]
    assert km.ACCESSIBLE_STEP_UP_TEXT not in out["reasons"]


def test_scorer_ordinary_step_up_keeps_the_rbi_text_when_not_cadence_only(m, monkeypatch):
    _forced(m, monkeypatch, 0.95)
    monkeypatch.setattr(m, "accessible_friction", True, raising=False)
    out = m.decide(_x(new_payee_txns=1), 0.0, [])  # nothing at stake: the no-amount guard steps up
    assert out["action"] == "step_up" and not out["friction_capped"]
    assert km.ACCESSIBLE_STEP_UP_TEXT not in out["reasons"]
    assert any(km.STEP_UP_MARK in r for r in out["reasons"])


def test_response_carries_review_queue(m, monkeypatch):
    from kya_fixtures import sessions

    for _, events in sessions("test")[:30]:
        r, d = m.score(events, details=True)
        assert r.review_queue == d["review_queue"]
        assert r.review_queue == (r.action == "hold" or (r.action == "block" and
                                                          "MANDATE_BAD_SIGNATURE" not in d["codes"]))


def test_dev_harness_never_reads_test_and_meets_the_construction_criteria(monkeypatch):
    """eval/dev_accessible.py on the small fixture data: test sessions are skipped, and criteria 1-3 and 5 (which
    follow from the construction) hold in both views."""
    from eval import dev_accessible
    from kya_fixtures import small_data

    import kya.model as kmod
    monkeypatch.setattr(dev_accessible, "train",
                        lambda *a, **k: kmod.train(*a, **{**k, "grid": kmod.GRID[:1]}))
    out = dev_accessible.run(small_data(), out_json=None, log=lambda s: None)
    for v in out["views"].values():
        assert not [f for f in v["failed"] if not f.startswith("4 ")]
        assert v["on"]["n"] == v["off"]["n"] > 0
        assert all("->step_up" in c for c in v["changes"])

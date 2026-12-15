import itertools

import pytest

from kya.policy import (
    ACTIONS,
    DEFAULT_COSTS,
    HARD_RULE_TRUST_CAP,
    CostMatrix,
    allow_all,
    cost_optimal_action,
    decide,
    expected_costs,
    hard_rule_floor,
    rule_features,
    rule_policy,
    trust_score,
)
from kya.schema import Event


# Expected costs worked by hand from the matrix:
#   allow = p*A, step_up = (1-p)*20 + 0.3*p*A, hold = (1-p)*150 + 0.1*p*A, block = (1-p)*500
@pytest.mark.parametrize(
    "p, amount, expected, best",
    [
        (0.01, 1_000, {"allow": 10.0, "step_up": 22.8, "hold": 149.5, "block": 495.0}, "allow"),
        (0.10, 1_000, {"allow": 100.0, "step_up": 48.0, "hold": 145.0, "block": 450.0}, "step_up"),
        (0.50, 50_000, {"allow": 25_000.0, "step_up": 7_510.0, "hold": 2_575.0, "block": 250.0}, "block"),
        (0.05, 50_000, {"allow": 2_500.0, "step_up": 769.0, "hold": 392.5, "block": 475.0}, "hold"),
        (0.90, 200, {"allow": 180.0, "step_up": 56.0, "hold": 33.0, "block": 50.0}, "hold"),
        (0.99, 0, {"allow": 0.0, "step_up": 0.2, "hold": 1.5, "block": 5.0}, "allow"),
    ],
)
def test_expected_costs_by_hand(p, amount, expected, best):
    ec = expected_costs(p, amount)
    assert set(ec) == set(ACTIONS)
    for a in ACTIONS:
        assert ec[a] == pytest.approx(expected[a])
    assert cost_optimal_action(p, amount) == best


def test_no_transaction_is_allow():
    assert expected_costs(0.7, None)["allow"] == 0.0
    assert cost_optimal_action(0.7, None) == "allow"


def test_certain_outcomes():
    assert cost_optimal_action(0.0, 1_000_000) == "allow"
    assert cost_optimal_action(1.0, 10) == "block"


def test_tie_goes_to_less_severe_action():
    # allow = step_up when p*A = (1-p)*20 + 0.3*p*A; with p = 0.5: 0.35*A = 10 -> A = 200/7
    amount = 200 / 7
    ec = expected_costs(0.5, amount)
    assert ec["allow"] == pytest.approx(ec["step_up"])
    assert cost_optimal_action(0.5, amount) == "allow"


def test_thresholds_move_with_amount():
    p = 0.2
    actions = [cost_optimal_action(p, a) for a in (50, 500, 5_000, 50_000, 500_000)]
    severities = [ACTIONS.index(a) for a in actions]
    assert severities == sorted(severities)
    assert actions[0] == "allow" and actions[-1] == "block"


def test_action_is_monotone_in_p():
    for amount in (100, 2_000, 30_000, 250_000):
        sev = [ACTIONS.index(cost_optimal_action(p / 100, amount)) for p in range(101)]
        assert sev == sorted(sev)


def test_custom_cost_matrix():
    cheap_block = CostMatrix(
        legit={"allow": 0, "step_up": 20, "hold": 150, "block": 10},
        fraud_share=dict(DEFAULT_COSTS.fraud_share),
    )
    # default: p=0.1, A=1000 -> step_up (48); cheap block: block = 0.9*10 = 9
    assert cost_optimal_action(0.1, 1_000) == "step_up"
    assert cost_optimal_action(0.1, 1_000, cheap_block) == "block"
    assert DEFAULT_COSTS.cost("block", False, 1e6) == 500
    assert DEFAULT_COSTS.cost("step_up", True, 1_000) == pytest.approx(300)


def test_cost_matrix_validation():
    with pytest.raises(ValueError):
        CostMatrix(legit={"allow": 0, "block": 500})
    with pytest.raises(ValueError):
        CostMatrix(fraud_share={"allow": 1, "step_up": -0.1, "hold": 0.1, "block": 0})
    with pytest.raises(ValueError):
        expected_costs(1.5, 100)
    with pytest.raises(ValueError):
        expected_costs(float("nan"), 100)


# --- overrides ---


def test_bad_signature_forces_block():
    d = decide(0.0, 100, ["MANDATE_SIGNATURE_INVALID"])
    assert d.model_action == "allow" and d.action == "block"
    assert d.overridden and d.overridden_by == ["MANDATE_SIGNATURE_INVALID"]


def test_violation_forces_at_least_hold():
    d = decide(0.0, 100, ["MANDATE_AMOUNT_EXCEEDED"])
    assert d.action == "hold" and d.overridden_by == ["MANDATE_AMOUNT_EXCEEDED"]
    # model already says block: override never lowers it
    d = decide(0.9, 100_000, ["MANDATE_PAYEE_NOT_ALLOWED"])
    assert d.model_action == "block" and d.action == "block"
    assert not d.overridden and d.overridden_by == []


def test_signature_beats_other_violations():
    floor, codes = hard_rule_floor(["MANDATE_EXPIRED", "MANDATE_BAD_SIGNATURE"])
    assert floor == "block" and codes == ["MANDATE_BAD_SIGNATURE"]


def test_informational_codes_do_not_override():
    for codes in ([], ["MANDATE_OK"], ["MANDATE_MISSING"], ["MANDATE_VALID", "MANDATE_ABSENT"], ["", None]):
        assert hard_rule_floor([c for c in codes if c is not None])[0] == "allow"
        assert decide(0.0, 500, [c for c in codes if c]).action == "allow"


def test_unknown_mandate_code_fails_safe():
    assert hard_rule_floor(["MANDATE_SOMETHING_NEW"]) == ("hold", ["MANDATE_SOMETHING_NEW"])
    assert hard_rule_floor(["NOT_A_MANDATE_CODE"])[0] == "allow"


def test_decide_matches_cost_optimal_without_codes():
    for p, a in itertools.product((0.0, 0.03, 0.2, 0.6, 1.0), (0, 300, 4_000, 90_000)):
        d = decide(p, a, guards=False)
        assert d.action == d.model_action == d.cost_optimal == cost_optimal_action(p, a)
        assert d.expected_costs == expected_costs(p, a)
        g = decide(p, a)
        assert g.cost_optimal == d.cost_optimal
        assert (g.action == d.action) == (g.guard == "")


def test_low_confidence_never_blocks_on_the_model_alone():
    # p = 0.6, A = 90,000: block is cheapest (200) but p < BLOCK_MIN_P, so hold (5,460) is taken
    d = decide(0.6, 90_000)
    assert d.cost_optimal == "block" and d.action == "hold" and d.guard == "LOW_CONFIDENCE_NO_BLOCK"
    assert decide(0.95, 90_000).action == "block"
    # a hard rule can still block at any p
    assert decide(0.6, 90_000, ["MANDATE_BAD_SIGNATURE"]).action == "block"


def test_risky_session_with_nothing_at_stake_is_stepped_up():
    d = decide(0.99, 0)
    assert d.cost_optimal == "allow" and d.action == "step_up" and d.guard == "RISKY_SESSION_NO_AMOUNT"
    assert decide(0.5, 0).action == "allow"
    assert decide(0.99, 0, guards=False).action == "allow"


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_amount_is_rejected(bad):
    with pytest.raises(ValueError):
        expected_costs(0.5, bad)
    with pytest.raises(ValueError):
        decide(0.5, bad)


# --- baselines ---


def test_allow_all():
    assert allow_all() == "allow"
    assert allow_all({"webdriver_flag": True}, amount=1e9) == "allow"


def test_rule_policy():
    assert rule_policy({"webdriver_flag": True, "amount_inr": 10}) == "block"
    assert rule_policy({"payee_new": True, "amount_inr": 25_000}) == "step_up"
    assert rule_policy({"payee_new": True, "amount_inr": 10_000}) == "allow"  # strictly above threshold
    assert rule_policy({"payee_new": False, "amount_inr": 900_000}) == "allow"
    assert rule_policy({}) == "allow"
    assert rule_policy({"payee_new": True, "amount_inr": 600}, amount_threshold=500) == "step_up"


def _ev(**kw):
    base = {"session_id": "S1", "account_id": "ACC0001", "ts_ms": 1, "page": "transfer"}
    base.update(kw)
    return base


def test_rule_features_from_events():
    events = [
        _ev(type="page_view", page="transfer", ts_ms=1),
        _ev(type="txn_initiate", amount_inr=500, payee_id="P1", payee_new=False, ts_ms=2),
        _ev(type="txn_initiate", amount_inr=20_000, payee_id="P9", payee_new=True, ts_ms=3),
    ]
    feats = rule_features(events)
    assert feats == {"webdriver_flag": False, "payee_new": True, "amount_inr": 20_000.0}
    assert rule_policy(feats) == "step_up"
    # works on schema Events too
    typed = [Event.model_validate(e) for e in events]
    assert rule_features(typed) == feats
    assert rule_features([_ev(type="page_view", page="x", webdriver_flag=True)])["webdriver_flag"] is True


# --- trust score ---


def test_trust_score_endpoints():
    assert trust_score(0.0, 1.0) == 100.0
    assert trust_score(1.0, 1.0) == 0.0
    assert trust_score(0.0, 1 / 3) == 80.0  # uniform class guess loses the full 20%
    assert trust_score(0.25, 1.0) == 75.0
    assert trust_score(0.0, 1.0, cap=HARD_RULE_TRUST_CAP["block"]) == 10.0


def test_trust_score_monotone():
    ps = [i / 20 for i in range(21)]
    cs = [1 / 3 + i * (2 / 3) / 10 for i in range(11)]
    for c in cs:
        t = [trust_score(p, c) for p in ps]
        assert t == sorted(t, reverse=True)
    for p in ps:
        t = [trust_score(p, c) for c in cs]
        assert t == sorted(t)
    for p, c in itertools.product(ps, cs):
        assert 0.0 <= trust_score(p, c) <= 100.0


def test_trust_score_validation():
    with pytest.raises(ValueError):
        trust_score(-0.1)
    with pytest.raises(ValueError):
        trust_score(0.5, n_classes=1)
    assert trust_score(0.0, 0.0) == 80.0  # confidence below 1/n is clipped


# --- analyst counterfactual capped by a valid mandate (display only) -----------------------------------------
def test_clamp_to_mandate_caps_the_shown_threshold_at_the_mandate_limit():
    from kya.policy import clamp_to_mandate, counterfactual

    d = decide(0.001, 6_500)
    cf = counterfactual(d, 0.001, 6_500)
    assert cf["allow_max_amount_inr"] > 28_000  # on fraud cost alone
    # one payment of 6,500 under a mandate whose tightest remaining limit is 12,000
    out = clamp_to_mandate(cf, d.action, 0.001, 6_500, (6_500.0, 12_000.0, "what is left of the mandate's per-session limit"))
    assert out["allow_max_amount_inr"] == pytest.approx(12_000)
    assert out["cost_only_max_amount_inr"] == pytest.approx(cf["allow_max_amount_inr"])
    assert "₹12,000" in out["text"] and "per-session limit" in out["text"]
    # a looser mandate leaves the counterfactual untouched
    assert clamp_to_mandate(cf, d.action, 0.001, 6_500, (6_500.0, 90_000.0, "cap")) == cf
    assert clamp_to_mandate(cf, d.action, 0.001, 6_500, None) == cf

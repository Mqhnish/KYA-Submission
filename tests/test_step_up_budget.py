"""Synthetic policy and candidate-selection checks."""
import pytest


def test_minimum_step_up_keeps_mandate_floors_and_other_actions():
    from kya import policy
    p, amount = .004, 10000
    assert policy.decide(p, amount).action == 'step_up'
    assert policy.decide(p, amount, min_step_up_p=.005).action == 'allow'
    assert policy.decide(.005, amount, min_step_up_p=.005).action == 'step_up'
    for codes in (['MANDATE_BAD_SIGNATURE'], ['MANDATE_EXPIRED']):
        before = policy.decide(p, amount, codes)
        after = policy.decide(p, amount, codes, min_step_up_p=.005)
        assert after.action == before.action
    for p in (.03, .5, .95):
        assert policy.decide(p, amount, min_step_up_p=.005).action == policy.decide(p, amount).action
    with pytest.raises(ValueError):
        policy.decide(.1, 100, min_step_up_p=-1)


def test_budget_selection_requires_both_views_and_no_fraud_regression():
    from copy import deepcopy
    from eval.dev_select import select_step_up_budget
    base = dict(legit_step_up_rate=.06, fraud_allowed=2, fraud_allowed_inr=10, legit_hold=1,
                legit_block=0, cost_total=100, n=10)
    candidates = {t: {v: deepcopy(base) for v in ('val_cv', 'train_oof_cv')} for t in (0., .005, .01)}
    for t in (.005, .01):
        for v in candidates[t].values():
            v.update(legit_step_up_rate=.04, cost_total=80)
    assert select_step_up_budget(candidates) == .005
    candidates[.005]['train_oof_cv']['fraud_allowed'] = 3
    assert select_step_up_budget(candidates) == .01
    candidates[.01]['val_cv']['legit_step_up_rate'] = .051
    assert select_step_up_budget(candidates) == 0


def test_waiver_cap_keeps_step_up_on_large_payments():
    from kya import policy
    p = .019
    assert policy.decide(p, 500_000).action == 'hold'  # far above the step-up band: the waiver never applies
    assert policy.decide(p, 500_000, min_step_up_p=.02).action == 'hold'
    assert policy.decide(p, 30_000).action == 'step_up'
    assert policy.decide(p, 30_000, min_step_up_p=.02).action == 'allow'  # uncapped: ₹570 expected loss waived
    assert policy.decide(p, 30_000, min_step_up_p=.02, max_waived_loss_inr=100).action == 'step_up'
    assert policy.decide(p, 5_000, min_step_up_p=.02, max_waived_loss_inr=100).action == 'allow'  # ₹95
    assert policy.decide(p, 5_300, min_step_up_p=.02, max_waived_loss_inr=100).action == 'step_up'  # ₹100.70
    assert policy.decide(p, 5_000).action == policy.decide(p, 5_000, max_waived_loss_inr=100).action  # needs a threshold
    with pytest.raises(ValueError):
        policy.decide(p, 5_000, min_step_up_p=.02, max_waived_loss_inr=-1)


def test_waiver_is_off_by_default_in_policy_and_model():
    from kya import policy
    from kya_fixtures import small_model
    assert policy.MIN_STEP_UP_P == 0.0 and policy.MAX_WAIVED_LOSS_INR is None
    assert policy.decide(.004, 10_000).action == 'step_up'
    assert getattr(small_model(), 'min_step_up_p', None) is None


def test_cap_selection_takes_the_smallest_qualifying_cap():
    from copy import deepcopy
    from eval.dev_select import select_waiver_cap
    base = dict(legit_step_up_rate=.04, fraud_allowed=2, fraud_allowed_inr=10, legit_hold=1, legit_block=0)
    c = {k: {v: deepcopy(base) for v in ('val_cv', 'train_oof_cv')} for k in ('off', 100.0, 250.0)}
    assert select_waiver_cap(c) == 100.0
    c[100.0]['val_cv']['fraud_allowed'] = 3
    assert select_waiver_cap(c) == 250.0
    c[250.0]['train_oof_cv']['legit_step_up_rate'] = .06
    assert select_waiver_cap(c) is None


def test_uncapped_waiver_would_release_a_large_low_risk_payment():
    from kya import policy
    # at p_fraud 0.1% the cost rule steps up ₹5,00,000 (expected loss ₹500); uncapped, the waiver would allow it
    assert policy.decide(.001, 500_000).action == 'step_up'
    assert policy.decide(.001, 500_000, min_step_up_p=.02).action == 'allow'
    assert policy.decide(.001, 500_000, min_step_up_p=.02, max_waived_loss_inr=100).action == 'step_up'

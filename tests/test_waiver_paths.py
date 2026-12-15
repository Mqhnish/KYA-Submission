"""The step-up waiver is switched in one place (policy.MIN_STEP_UP_P, policy.MAX_WAIVED_LOSS_INR) and every path
agrees with it: KYAModel.score() behind POST /score, the evaluation's batch path, the analyst counterfactual and the
evaluation's counterfactual check. Synthetic fixtures only (tests/kya_fixtures.py); no test split is read."""
import itertools
import math

import numpy as np
import pytest

from kya import policy


@pytest.fixture
def waiver_on(monkeypatch):
    monkeypatch.setattr(policy, "MIN_STEP_UP_P", 0.02)
    monkeypatch.setattr(policy, "MAX_WAIVED_LOSS_INR", 100.0)


def test_module_settings_switch_the_waiver(waiver_on):
    # p 0.019, ₹5,000: the cost rule steps up; expected loss ₹95 is within the cap
    d = policy.decide(.019, 5_000)
    assert (d.action, d.guard, d.chosen_by) == ("allow", "MIN_STEP_UP_PROBABILITY", "guard")
    assert policy.decide(.019, 5_300).action == "step_up"  # ₹100.70 is over the cap
    assert policy.decide(.019, 5_000, min_step_up_p=0.0).action == "step_up"  # a harness can still compare candidates


def test_waived_threshold_matches_decide(waiver_on):
    ps = [1e-4, 5e-4, .001, .002, .005, .01, .0199, .02, .03, .2]
    for p in ps:
        x = policy.waived_allow_max_amount(p)
        if x is None or not math.isfinite(x) or x <= 0:
            continue
        assert policy.decide(p, x * (1 - 1e-9)).action == "allow"
        assert policy.decide(p, x * (1 + 1e-6) + 0.01).action != "allow"
        if p < .02:
            assert x >= policy.allow_max_amount(p)
        else:
            assert x == policy.allow_max_amount(p)


def test_waived_threshold_without_cap(monkeypatch):
    monkeypatch.setattr(policy, "MIN_STEP_UP_P", 0.02)
    for p in (.001, .01, .019):
        x = policy.waived_allow_max_amount(p)
        assert policy.decide(p, x * (1 - 1e-9)).action == "allow"
        assert policy.decide(p, x * (1 + 1e-6) + 0.01).action == "hold"  # the step-up band was waived whole


def test_counterfactual_describes_the_waiver(waiver_on):
    d = policy.decide(.019, 5_000)
    cf = policy.counterfactual(d, .019, 5_000)
    assert "without a step-up" in cf["text"] and "₹100 limit" in cf["text"]
    x = cf["allow_max_amount_inr"]
    assert x == pytest.approx(100 / .019)
    assert policy.decide(.019, x * (1 - 1e-9)).action == "allow"
    assert policy.decide(.019, x * (1 + 1e-6) + .01).action == "step_up"


def test_counterfactual_is_unchanged_with_the_waiver_off():
    for p, amount in itertools.product((.001, .01, .019, .1), (500, 5_000, 50_000)):
        d = policy.decide(p, amount)
        cf = policy.counterfactual(d, p, amount)
        assert cf["allow_max_amount_inr"] in (None, policy.allow_max_amount(p)) or \
            cf["allow_max_amount_inr"] == pytest.approx(policy.allow_max_amount(p))


def _val_rows():
    from kya_fixtures import small_dataset, sessions
    X, metas, split_of = small_dataset()
    idx = [i for i, m in enumerate(metas) if split_of[m["session_id"]] == "val"]
    events = dict((m["session_id"], e) for m, e in sessions("val"))
    return X[idx], [metas[i] for i in idx], [events[metas[i]["session_id"]] for i in idx]


def test_scoring_and_batch_paths_agree_with_the_waiver_on(waiver_on):
    from eval.run import batch_actions, counterfactual_check
    from kya_fixtures import small_model
    model = small_model()
    X, metas, evs = _val_rows()
    batch, p, _ = batch_actions(model, X, metas)
    details = [model.score(e, details=True)[1] for e in evs]
    assert [d["action"] for d in details] == batch
    assert np.allclose([d["p_fraud"] for d in details], p)
    check = counterfactual_check(details)
    assert check["consistent"] == check["with_amount_threshold"]


def test_waived_session_says_why(waiver_on):
    from kya_fixtures import small_model
    model = small_model()
    X, metas, _ = _val_rows()
    for x in X:
        pf = model.predict_one(x)["p_fraud"]
        lo, hi = policy.allow_max_amount(pf), policy.waived_allow_max_amount(pf)
        if lo is not None and hi is not None and math.isfinite(hi) and hi > lo + 2:
            break
    else:
        pytest.skip("no val session with a waivable fraud estimate in the small fixture")
    amount = (lo + hi) / 2
    out = model.decide(x, amount, [])
    assert out["action"] == "allow" and out["guard"] == "MIN_STEP_UP_PROBABILITY"
    assert any("no additional factor of authentication is asked for" in r for r in out["reasons"])
    assert "without a step-up" in out["analyst_counterfactual"]["text"]

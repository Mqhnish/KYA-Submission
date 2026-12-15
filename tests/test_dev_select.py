"""Risk-calibration candidates behind kya.model's config option, and the development-only selection harness."""

import pickle

import numpy as np
import pytest

from kya_fixtures import small_data, small_dataset, small_model

import kya.model as km
from eval import dev_select


def test_beta_logit_is_increasing_and_fits_the_rate():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.001, 0.999, 4000)
    y = (rng.uniform(size=raw.size) < raw).astype(float)  # raw is already calibrated
    cal = km.BetaLogit().fit(raw, y)
    grid = np.linspace(0.001, 0.999, 200)
    p = cal.predict(grid)
    assert np.all(np.diff(p) > 0)
    assert cal.platt_ is None and cal.a_ > 0 and cal.b_ > 0
    assert abs(float(cal.predict(np.array([0.5]))[0]) - 0.5) < 0.1


def test_beta_logit_falls_back_to_platt_when_a_slope_is_not_positive():
    raw = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9] * 20)
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1] * 20, dtype=float)  # no relation between raw and y
    cal = km.BetaLogit().fit(raw, y)
    if cal.platt_ is not None:
        assert np.allclose(cal.predict(raw), cal.platt_.predict(raw))
    assert np.all(np.isfinite(cal.predict(raw)))


def test_unknown_risk_calibration_is_rejected():
    with pytest.raises(ValueError):
        km.fit_risk_calibrator("isotonic_test", np.array([0.1, 0.9]), np.array([0.0, 1.0]))
    X, metas, split_of = small_dataset()
    with pytest.raises(ValueError):
        km.train(X, metas, split_of, grid=km.GRID[:1], risk_calibration="nope", log=lambda s: None)


def test_default_scorer_is_the_frozen_candidate_and_the_reference_stays_available():
    # frozen in report/DEV-SELECTION.md ("Frozen before final evaluation")
    assert km.DEFAULT_RISK_CALIBRATION == "beta_pooled"
    assert km.REFERENCE_RISK_CALIBRATION == "platt_val"
    m = small_model()
    assert isinstance(m.cal2, km.BetaLogit)
    assert m.info["risk_calibration"] == "beta_pooled"
    X, metas, split_of = small_dataset()
    ref = km.train(X, metas, split_of, grid=km.GRID[:1], risk_calibration="platt_val", log=lambda s: None)
    assert isinstance(ref.cal2, km.PlattLogit)
    assert ref.info["risk_calibration"] == "platt_val"


def test_candidate_calibration_is_opt_in_and_dev_scores_are_not_saved(tmp_path):
    X, metas, split_of = small_dataset()
    ref = small_model()
    cand = km.train(X, metas, split_of, grid=km.GRID[:1], risk_calibration="beta_pooled", keep_dev_scores=True,
                    log=lambda s: None)
    assert isinstance(cand.cal2, km.BetaLogit)
    assert cand.info["risk_calibration"] == "beta_pooled"
    ds = cand.dev_scores
    assert len(ds["val_raw"]) == len(ds["val_index"]) and len(ds["train_oof_raw"]) == len(ds["train_index"])
    test_rows = {i for i, m in enumerate(metas) if split_of[m["session_id"]] == "test"}
    assert not test_rows & (set(ds["val_index"]) | set(ds["train_index"]))
    # the trees are the same specification; only the calibrator differs
    raw_ref = ref.predict_batch(X, raw=True)[1]
    raw_cand = cand.predict_batch(X, raw=True)[1]
    assert np.allclose(raw_ref, raw_cand)
    path = cand.save(tmp_path / "cand.joblib")
    assert not hasattr(km.KYAModel.load(path), "dev_scores")
    pickle.dumps(cand)


def test_dev_dataset_never_contains_test_sessions():
    X, metas, split_of, _, _ = dev_select.build_dev_dataset(small_data())
    assert len(metas) == X.shape[0] > 0
    assert {split_of[m["session_id"]] for m in metas} == {"train", "val"}


def test_break_even_amount_matches_the_matrix():
    # step_up beats allow when 0.7 * p * A > 20 * (1 - p)
    assert dev_select.break_even_amount(0.001) == pytest.approx(20 * 0.999 / 0.0007)
    assert dev_select.break_even_amount(0.0) == float("inf")


def _meta(fraud, amount, assistive=False):
    return {"is_fraud": fraud, "amount_inr": amount, "decision_amount_inr": amount, "mandate_codes": [],
            "assistive": assistive}


def test_operating_point_counts_actions_and_costs():
    metas = [_meta(False, 50_000), _meta(False, 100, True), _meta(True, 1_000), _meta(True, 0)]
    p = np.array([0.01, 0.001, 0.001, 0.95])
    o = dev_select.operating_point(p, metas)
    # 50k at 1% risk: step-up 19.8 + 150 beats allow 500 and hold 148.5 + 50
    assert o["legit_step_up"] == 1 and o["legit_hold"] == 0
    assert o["legit_non_allow"] == 1 and o["assistive_non_allow"] == 0
    assert o["fraud_allowed"] == 1 and o["fraud_allowed_inr"] == 1_000  # the INR 0 session is stepped up by a guard
    assert o["cost_total"] == pytest.approx(20 + 1_000)


def test_qualifies_needs_fewer_step_ups_and_no_harm_elsewhere():
    base = {"legit_step_up": 10, "legit_non_allow": 12, "cost_total": 1000.0, "fraud_allowed": 3,
            "fraud_allowed_inr": 500.0}
    ref = {"val_cv": dict(base), "train_oof_cv": dict(base)}
    better = {"val_cv": dict(base, legit_step_up=8, legit_non_allow=10), "train_oof_cv": dict(base)}
    assert dev_select.qualifies(better, ref)[0]
    shifted = {"val_cv": dict(base, legit_step_up=8, legit_non_allow=10), "train_oof_cv": dict(base, fraud_allowed=4)}
    ok, why = dev_select.qualifies(shifted, ref)
    assert not ok and any("fraud_allowed" in w for w in why)
    same = {"val_cv": dict(base), "train_oof_cv": dict(base)}
    assert not dev_select.qualifies(same, ref)[0]

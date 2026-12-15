"""Development study safeguards using synthetic data only."""
import json

import numpy as np
import pytest

from eval import dev_exposure as study
from kya import model
from kya_fixtures import small_dataset, small_model


def test_exposure_is_capped_and_finite():
    np.testing.assert_array_equal(model.exposure_weights([0, 3000, 24000, 1000000]), [1, 2, 5, 5])
    for invalid in (-1, np.inf, np.nan):
        with pytest.raises(ValueError):
            model.exposure_weights([invalid])


def test_risk_weighting_preserves_operator_fits(monkeypatch):
    X, metas, split = small_dataset()
    spec = small_model().info
    rows = [dict(m, source="real_agent", decision_amount_inr=3000 if split[m["session_id"]] == "train"
                 else -1) for m in metas]
    fits = []
    original = model._fit_tree

    def capture(params, x, y, weights):
        fits.append((x.shape[1], weights))
        return original(params, x, y, weights)

    monkeypatch.setattr(model, "_fit_tree", capture)
    fitted = model.train(X, rows, split, recorded_weight=5, weight_exposure=True,
                         fixed_spec=spec, log=lambda *_: None)
    assert fitted.info["weight_exposure"]
    for width, expected in ((X.shape[1], 5), (X.shape[1] + 3, 10)):
        samples = [w for n, w in fits if n == width]
        assert len(samples) == model.OOF_FOLDS + 1
        for weights in samples:
            np.testing.assert_array_equal(weights, np.full(len(weights), expected))


def test_choose_requires_every_safeguard():
    base = dict(per_1000_sessions_inr=100, fraud_allowed=1, fraud_allowed_inr=10, fraud_loss_inr=15,
                step_up=1, severe=1, consented_human=2, real_agent=3)
    rows = {"reference-beta": base, "tie": base.copy()}
    assert study.choose(rows) == "reference-beta"
    for metric in list(base)[1:]:
        delta = -1 if metric in ("consented_human", "real_agent") else 1
        rows[metric] = {**base, metric: base[metric] + delta, "per_1000_sessions_inr": 1}
    rows["safe"] = dict(base, per_1000_sessions_inr=90)
    assert study.choose(rows) == "safe"


def test_exclude_fraud_from_legitimate_agent_count():
    metas = [dict(source="real_agent", is_fraud=f, amount_inr=500) for f in (False, True)]
    row = study.summarize(["hold", "allow"], metas)
    assert row["real_agent_total"] == row["severe"] == 1
    assert row["real_agent"] == 0
    assert row["fraud_allowed_inr"] == 500


def test_reject_mixed_export(tmp_path):
    (tmp_path / "split.json").write_text(json.dumps({"sessions": {"test": ["x"]}}))
    with pytest.raises(ValueError, match="development-only"):
        study.compare(tmp_path)


def test_waiver_respects_amount_probability_and_mandates():
    metas = [dict(decision_amount_inr=amount, mandate_codes=codes) for amount, codes in (
        (8000, []), (8001, []), (4000, []), (8000, ["AFA_REQUIRED"]),
        (8000, ["MANDATE_BAD_SIGNATURE"]), (8000, ["SCOPE_AMOUNT_EXCEEDED"]))]
    actions = study.bounded_actions([.005, .005, .01, .005, .005, .005], metas, 40)
    assert actions == ["allow", "step_up", "step_up", "step_up", "block", "hold"]


def test_followup_must_preserve_fraud_savings_and_prefer_smaller_cap():
    base = dict(per_1000_sessions_inr=100, fraud_allowed=3, fraud_allowed_inr=30, fraud_loss_inr=50,
                step_up=5, severe=1, consented_human=2, real_agent=3)
    a5 = dict(base, fraud_allowed=2, fraud_allowed_inr=10, fraud_loss_inr=40, step_up=6)
    improved = dict(a5, per_1000_sessions_inr=80, step_up=4)
    rows = {"reference-beta": base, "A5-beta": a5, "A5-cap40": improved, "A5-cap60": improved,
            "A5-cap100": dict(improved, per_1000_sessions_inr=70, fraud_allowed_inr=11)}
    assert study.choose_followup(rows) == "A5-cap40"

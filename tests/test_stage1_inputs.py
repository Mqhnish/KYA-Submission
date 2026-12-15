"""Synthetic checks of stage-1 feature eligibility; no real splits are loaded."""
import numpy as np
import pytest
from kya import model
from kya.features import feature_names


@pytest.mark.parametrize('method', ['reference', 'no_mandate_use', 'rule_signals'])
def test_input_candidates_mask_only_the_declared_features(monkeypatch, method):
    names = feature_names()
    captured = []

    class Estimator:
        def fit(self, X, y):
            captured.append(X.copy())
            return self

        def predict_proba(self, X):
            return np.full((len(X), 3), 1 / 3)

    monkeypatch.setattr(model, '_hgb', lambda _: Estimator())
    X = np.ones((12, len(names)))
    tr = np.arange(12) < 6
    model.fit_stage1(X, names, np.tile(np.arange(3), 4), np.arange(12), tr, ~tr,
                     method=method, grid=[{}], oof=False, log=lambda _: None)
    used = captured[0][0]
    for name in ('webdriver_flag', 'script_user_agent'):
        assert used[names.index(name)] == (1 if method == 'rule_signals' else 0)
    for name in ('mandate_cap_utilisation', 'mandate_near_cap_share', 'mandate_window_velocity',
                 'mandate_expiry_left_frac', 'mandate_first_payee_txns'):
        assert used[names.index(name)] == (0 if method == 'no_mandate_use' else 1)
    assert used[names.index('agent_declared')] == 1
    assert np.all(X == 1), 'masking must not mutate inputs used by stage 2'

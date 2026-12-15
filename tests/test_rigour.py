"""Rigour helpers use synthetic arrays only; no repository sessions are read."""
import numpy as np
import pytest
from eval.metrics import (account_bootstrap, calibration_check, framework_table, evaluation_rigour, render_rigour)
from eval.run import summary_intervals


def test_reliability_endpoints_empty_bins_and_known_scores():
    c = calibration_check([0, 1, 1, 0], [0, 1, .8, .2])
    assert c['brier'] == pytest.approx(.02)
    assert c['ece'] == pytest.approx(.1)
    assert len(c['reliability']) == 10
    assert c['reliability'][-1]['n'] == 1
    assert c['reliability'][1]['mean_p'] is None
    assert sum(b['n'] for b in c['reliability']) == 4
    with pytest.raises(ValueError):
        calibration_check([0], [float('nan')])


def test_whole_accounts_keep_all_sessions_and_multiplicity():
    # Unequal cluster sizes; all legit so costs have a hand-computable bootstrap.
    args = (['a', 'a', 'a', 'b'], ['human'] * 4, ['human'] * 4, [0] * 4,
            [.1] * 4, ['step_up'] * 3 + ['block'], [0] * 4)
    r = account_bootstrap(*args)
    rng = np.random.default_rng(2026)
    costs = []
    for _ in range(1000):
        chosen = rng.integers(2, size=2)
        na, nb = sum(chosen == 0), sum(chosen == 1)
        costs.append(1000 * (60 * na + 500 * nb) / (3 * na + nb))
    ci = r['intervals']['cost_per_1000']
    assert ci['low'] == np.percentile(costs, 2.5)
    assert ci['high'] == np.percentile(costs, 97.5)
    assert r == account_bootstrap(*args)
    assert r['intervals']['roc_auc']['valid_draws'] == 0
    assert r['intervals']['roc_auc']['low'] is None
    assert r['intervals']['recall_scripted_bot']['low'] is None
    assert r['intervals']['legit_hold_block_per_1000']['estimate'] == 250


def test_frameworks_only_named_heldouts_and_undefined_auc():
    r = framework_table(['old', 'new', 'new'], ['new', 'missing'],
                        ['human', 'llm_agent', 'llm_agent'], ['human', 'llm_agent', 'human'],
                        [0, 0, 0], [.1, .2, .3])
    assert list(r) == ['new']
    assert r['new']['macro_f1'] == pytest.approx(2/3)
    assert r['new']['roc_auc'] is None


def test_shared_pipeline_and_summary_rendering():
    r = evaluation_rigour(['a', 'b', 'c'], ['f'] * 3, ['f'],
                          ['human', 'scripted_bot', 'llm_agent'],
                          ['human', 'scripted_bot', 'llm_agent'], np.eye(3),
                          [0, 1, 0], [.1, .9, .2], ['allow', 'block', 'step_up'], [10, 20, 30], draws=10)
    assert set(r['calibration']) == {'p_fraud', 'human', 'scripted_bot', 'llm_agent'}
    assert r['bootstrap']['all']['intervals']['macro_f1']['estimate'] == 1
    assert '## Calibration check' in render_rigour(r)
    lines = summary_intervals(['## Results summary table', '| Metric | KYA | Test set | Baseline |',
                               '|---|---|---|---|', '| Macro-F1, human | 1 | synthetic | — |',
                               '| p50 / p95 | 1 | synthetic | — |', '### Next'], r)
    assert any('95% account-bootstrap interval' in l for l in lines)
    assert any('[1, 1]' in l for l in lines)
    assert any('Legitimate step-up rate' in l for l in lines)


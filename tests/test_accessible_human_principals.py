"""G9 re-registration of accessibility-safe friction (report/DEV-SELECTION.md, "2026-12-04 — G9 re-registration"):
the cadence-only definition behind ``policy.CADENCE_ONLY_HUMAN_PRINCIPALS`` and the development harness that runs it.
Synthetic features only; no split is read."""

from __future__ import annotations

import numpy as np
import pytest

from eval import dev_accessible as da
from kya import policy
from kya.features import feature_names

NAMES = feature_names()


def human(**over) -> dict[str, float]:
    """A human acting directly: known payee, usual amount, history, no agent, no mandate, mandate-use features missing."""
    f = {n: 0.0 for n in NAMES}
    f.update(txn_count=1, has_history=1, amount_z_max=0.5, distinct_user_agents=1, untrusted_event_ratio=0.0,
             agent_provenance_issues=-1, agent_reputation=-1)
    f.update({n: -1.0 for n in policy.MANDATE_USE_WINDOW_FEATURES})
    f.update(over)
    return f


AGENT_WITH_VALID_MANDATE = dict(agent_declared=1, mandate_present=1, mandate_valid=1, mandate_cap_utilisation=0.97,
                                mandate_near_cap_share=0.8, mandate_window_velocity=1.4, mandate_expiry_left_frac=0.5)


@pytest.fixture
def human_rule(monkeypatch):
    monkeypatch.setattr(policy, "CADENCE_ONLY_HUMAN_PRINCIPALS", True)


def test_setting_is_off_by_default_and_keeps_the_first_definition():
    assert policy.CADENCE_ONLY_HUMAN_PRINCIPALS is False
    # the gap the reviewer found: an agent under a valid mandate near its cap counts as cadence-only
    assert policy.cadence_only(human(**AGENT_WITH_VALID_MANDATE), ["MANDATE_VALID"])


def test_a_human_acting_directly_stays_cadence_only(human_rule):
    assert policy.cadence_only(human())
    assert policy.cadence_only({k: v for k, v in human().items() if k not in policy.MANDATE_USE_WINDOW_FEATURES})


@pytest.mark.parametrize("over", [
    AGENT_WITH_VALID_MANDATE,
    dict(agent_declared=1),
    dict(mandate_present=1, mandate_valid=1),
    *[{name: 0.0} for name in policy.MANDATE_USE_WINDOW_FEATURES],
    *[{name: 0.95} for name in policy.MANDATE_USE_WINDOW_FEATURES],
])
def test_agents_mandates_and_mandate_use_rule_it_out(human_rule, over):
    assert not policy.cadence_only(human(**over), ["MANDATE_VALID"] if over.get("mandate_present") else [])


def test_first_definition_checks_still_apply(human_rule):
    assert not policy.cadence_only(human(new_payee_txns=1))
    assert not policy.cadence_only(human(webdriver_flag=1))
    assert not policy.cadence_only(human(mandate_scope_violations=1))


def test_flag_on_no_longer_lowers_an_agent_hold(human_rule):
    f = human(**AGENT_WITH_VALID_MANDATE)
    d = policy.decide(0.5, 5_000.0, ["MANDATE_VALID"], features=f, accessible_friction=True)
    assert d.action in ("hold", "block") and not d.cadence_only and not d.friction_capped
    h = policy.decide(0.5, 5_000.0, [], features=human(), accessible_friction=True)
    assert h.action == "step_up" and h.cadence_only and h.friction_capped


def test_cadence_rule_switches_the_module_setting_and_restores_it():
    with da.cadence_rule("human_principals"):
        assert policy.CADENCE_ONLY_HUMAN_PRINCIPALS is True
        assert not policy.cadence_only(human(**AGENT_WITH_VALID_MANDATE), ["MANDATE_VALID"])
    assert policy.CADENCE_ONLY_HUMAN_PRINCIPALS is False
    with pytest.raises(ValueError):
        with da.cadence_rule("lenient"):
            pass
    with pytest.raises(RuntimeError):
        with da.cadence_rule("human_principals"):
            raise RuntimeError
    assert policy.CADENCE_ONLY_HUMAN_PRINCIPALS is False


def _metas(rows):
    return [dict(is_fraud=fr, assistive=asv, amount_inr=amt, decision_amount_inr=amt, mandate_codes=codes,
                 scenario=sc) for fr, asv, amt, codes, sc in rows]


def test_outcome_counts_agent_sessions_and_criterion_6_catches_them():
    rows = [(False, True, 2_000.0, [], "benign"), (True, False, 9_000.0, ["MANDATE_VALID"], "mandate_gaming")]
    metas = _metas(rows)
    feats = [human(), human(**AGENT_WITH_VALID_MANDATE)]
    X = np.array([[f[n] for n in NAMES] for f in feats])
    p = np.array([0.5, 0.5])
    off = da.actions(p, X, metas, False)
    with da.cadence_rule("first"):
        loose = da.actions(p, X, metas, True)
    with da.cadence_rule("human_principals"):
        strict = da.actions(p, X, metas, True)
    o_off, o_loose, o_strict = (da.outcome(d, metas, X) for d in (off, loose, strict))
    assert o_loose["cadence_only_agent_or_mandate"] == 1
    assert o_loose["cadence_only_by_scenario"] == {"benign": 1, "mandate_gaming": 1}
    assert any(f.startswith("6 ") for f in da.criteria(o_off, o_loose))
    assert o_strict["cadence_only_agent_or_mandate"] == 0
    assert o_strict["cadence_only_by_scenario"] == {"benign": 1}
    assert not any(f.startswith("6 ") for f in da.criteria(o_off, o_strict))
    assert da.outcome(strict, metas)["cadence_only_agent_or_mandate"] == 0  # no features: not counted


def test_cli_rejects_an_unknown_rule():
    with pytest.raises(SystemExit):
        da.main(["--rule", "lenient"])

"""Synthetic checks for the legitimate hold/block diagnosis (eval.dev_select --holds-diagnosis)."""
import numpy as np

from kya import policy
from kya.features import feature_names


def test_causes_follow_the_policy():
    from eval.dev_select import hold_block_cause
    assert hold_block_cause(policy.decide(.5, 100_000), .5) == "low_confidence_guard_hold"
    assert hold_block_cause(policy.decide(.95, 100_000), .95) == "model_block"
    assert hold_block_cause(policy.decide(.1, 20_000), .1) == "cost_hold_elevated_risk"
    assert hold_block_cause(policy.decide(.025, 30_000), .025) == "cost_hold_low_risk"
    assert hold_block_cause(policy.decide(.001, 100, ["SCOPE_PAYEE_NOT_ALLOWED"]), .001) == "mandate_floor"


def test_cells_count_both_labels_and_the_cost_of_a_step_up():
    from eval.dev_select import hold_block_cells
    names = feature_names()
    X = np.zeros((3, len(names)))
    X[0, names.index("new_payee_txns")] = 1
    metas = [dict(session_id=f"s{i}", agent_class="human", is_fraud=f, amount_inr=a, decision_amount_inr=a,
                  mandate_codes=[], assistive=False) for i, (f, a) in enumerate([(0, 20_000), (1, 20_000), (0, 100)])]
    out = hold_block_cells(np.array([.1, .1, .001]), metas, X)
    e = out["cells"]["cost_hold_elevated_risk"]
    assert (e["legit"], e["fraud"]) == (1, 1)
    assert e["legit_cost_if_step_up"] == 20 - 150 and e["fraud_cost_if_step_up"] == .2 * 20_000
    assert out["legit_hold_block"] == 1 and out["legit_cases"][0]["new_payee"]
    assert out["legit_hold_block_per_1000"] == 1000 / 3

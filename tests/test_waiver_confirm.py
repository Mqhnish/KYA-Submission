"""The G1-C confirmation gate (report/DEV-SELECTION.md), applied to synthetic run() outputs. Nothing is scored."""
import copy

import pytest

from eval.dev_crossfit import CONFIRM_NOT_ABOVE_REFERENCE, confirm_waiver

POLICY = {"legit_step_up_rate": 0.04, "fraud_allowed": 10, "fraud_allowed_inr": 500.0, "legit_hold": 5,
          "legit_block": 2, "legit_hold_block_per_1000": 9.0, "cost_per_1000": 10_000.0}


def view(**waiver):
    return {"reference_policy": dict(POLICY), "waiver_policy": dict(POLICY, legit_step_up_rate=0.02, **waiver)}


def output():
    return {"waiver": [0.02, 100.0], "data_fingerprint": "f" * 40,
            "calibration_only": {"beta_pooled": {"val_cv": view(), "train_oof_cv": view()}},
            "results": {"beta_pooled": {"summary": {"val": view(), "train": view(), "all": view()}}}}


VIEWS = [("calibration_only", ("beta_pooled", "val_cv"), "calibration-only val_cv"),
         ("calibration_only", ("beta_pooled", "train_oof_cv"), "calibration-only train_oof_cv"),
         ("results", ("beta_pooled", "summary", "val"), "cross-fitted val"),
         ("results", ("beta_pooled", "summary", "train"), "cross-fitted train")]


def _policy(out, top, path):
    d = out[top]
    for k in path:
        d = d[k]
    return d["waiver_policy"]


def test_equal_to_reference_with_fewer_step_ups_is_confirmed():
    res = confirm_waiver(output())
    assert res["confirmed"] and res["failures"] == [] and len(res["views"]) == 4


@pytest.mark.parametrize("top, path, name", VIEWS)
@pytest.mark.parametrize("key", CONFIRM_NOT_ABOVE_REFERENCE)
def test_any_increase_over_the_reference_in_any_view_fails(top, path, name, key):
    out = output()
    _policy(out, top, path)[key] += 1
    res = confirm_waiver(out)
    assert not res["confirmed"] and len(res["failures"]) == 1
    assert res["failures"][0].startswith(f"{name}: {key} (") and not res["views"][name]["checks"][key]


@pytest.mark.parametrize("top, path, name", VIEWS)
def test_step_up_budget_is_inclusive_and_applies_in_every_view(top, path, name):
    out = output()
    _policy(out, top, path)["legit_step_up_rate"] = 0.05
    assert confirm_waiver(out)["confirmed"]
    _policy(out, top, path)["legit_step_up_rate"] = 0.0501
    res = confirm_waiver(out)
    assert res["failures"] == [f"{name}: legit_step_up_rate (0.0501 with the waiver, budget 0.05)"]


def test_the_all_sessions_view_is_reported_elsewhere_not_gated():
    out = output()
    out["results"]["beta_pooled"]["summary"]["all"]["waiver_policy"]["fraud_allowed"] += 5
    assert confirm_waiver(out)["confirmed"]


def test_refuses_a_run_made_with_another_waiver():
    out = output()
    out["waiver"] = [0.01, 100.0]
    with pytest.raises(ValueError, match="registered one"):
        confirm_waiver(out)
    out = copy.deepcopy(output())
    out["waiver"] = None
    with pytest.raises(ValueError):
        confirm_waiver(out)

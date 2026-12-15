"""The RESULTS.md step-up row compares legitimate decisions with the earlier scorer only on matching data."""

from __future__ import annotations

import json

from eval.run import friction_against_reference


def _side(step_up, hold, block, non_allow, n=682):
    return {"legit_sessions": n, "legit_non_allow": non_allow, "legit_step_up": step_up, "legit_hold": hold,
            "legit_block": block, "legit_step_up_rate": step_up / n}


def _write(tmp_path, fp="abc", cal="beta_pooled", cand=None):
    p = tmp_path / "final_compare.json"
    p.write_text(json.dumps({
        "data_fingerprint": fp,
        "configs": {"reference": {"risk_calibration": "platt_val"}, "candidate": {"risk_calibration": cal}},
        "results": {"reference": _side(53, 3, 0, 56), "candidate": cand or _side(51, 5, 0, 56)},
    }))
    return p


def _run(step_up_rate=51 / 682, fp="abc", cal="beta_pooled"):
    return {"dataset": {"fingerprint": fp}, "model": {"risk_calibration": cal},
            "policies": {"kya": {"all_test": {"cost": {"legit_step_up_rate": step_up_rate}}}}}


def test_unchanged_allows_are_reported_as_no_improvement(tmp_path):
    note = friction_against_reference(_run(), _write(tmp_path))
    assert note is not None
    assert "no improvement in legitimate friction" in note
    assert "legitimate allows 626 → 626" in note
    assert "step-ups 53 → 51" in note and "holds 3 → 5" in note


def test_more_allows_are_not_called_no_improvement(tmp_path):
    note = friction_against_reference(_run(50 / 682), _write(tmp_path, cand=_side(50, 3, 0, 53)))
    assert note is not None and "no improvement" not in note and "629" in note


def test_note_needs_matching_data_calibration_and_rate(tmp_path):
    p = _write(tmp_path)
    assert friction_against_reference(_run(fp="other"), p) is None
    assert friction_against_reference(_run(cal="platt_val"), p) is None
    assert friction_against_reference(_run(step_up_rate=0.07), p) is None
    assert friction_against_reference(_run(), tmp_path / "missing.json") is None

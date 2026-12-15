"""eval/run.py helpers added with decision receipts: prevalence re-weighting, the receipt log check, the counterfactual
check and the mandate-attack summary (on the small fixture data, never on data/)."""

from __future__ import annotations

import numpy as np
import pytest

from eval.metrics import cost_summary, per_1000_at_prevalence
from eval.run import counterfactual_check, mandate_attacks, receipts_check
from kya_fixtures import sessions, small_dataset, small_model


def test_prevalence_reweighting():
    c = np.array([0.0, 20.0, 1000.0, 300.0])
    f = np.array([False, False, True, True])
    # 1000 * (0.01 * mean(1000, 300) + 0.99 * mean(0, 20))
    assert per_1000_at_prevalence(c, f, 0.01) == pytest.approx(1000 * (0.01 * 650 + 0.99 * 10))
    assert per_1000_at_prevalence(c, np.zeros(4, bool)) is None
    s = cost_summary(["allow", "step_up", "allow", "step_up"], f, [0, 0, 1000, 1000])
    assert s["per_1000_at_0.01_fraud_inr"] == pytest.approx(1000 * (0.01 * 650 + 0.99 * 10))
    assert s["fraud_allowed"] == 1 and s["fraud_allowed_inr"] == 1000.0
    assert s["legit_action_counts"] == {"allow": 1, "step_up": 1, "hold": 0, "block": 0}


@pytest.fixture(scope="module")
def scored():
    m = small_model()
    _, metas, _ = small_dataset()
    by_meta = {mm["session_id"]: mm for mm in metas}
    tm, by_id, resp, det = [], {}, [], []
    for meta, ev in sessions("test")[:120]:
        r, d = m.score(ev, details=True)
        tm.append(by_meta[meta["session_id"]])
        by_id[meta["session_id"]] = ev
        resp.append(r)
        det.append(d)
    return m, tm, by_id, resp, det


def test_receipts_check(scored):
    m, tm, by_id, resp, det = scored
    out = receipts_check(m, tm, by_id, resp, det, tamper_at=(10, 20, 30))
    assert out["entries"] == len(tm) and out["verified"]
    t = out["tamper"]
    assert t["edit one action"]["detected"] and t["delete one entry"]["detected"] and t["swap two entries"]["detected"]
    assert not t["cut the last entry (no anchored head)"]["detected"]
    assert t["cut the last entry, head anchored"]["detected"]


def test_counterfactual_check_is_consistent(scored):
    *_, det = scored
    out = counterfactual_check(det)
    assert out["with_amount_threshold"] > 0 and out["consistent"] == out["with_amount_threshold"]
    assert sum(out["chosen_by"].values()) == len(det)


def test_mandate_attacks_summary(scored):
    _, tm, _, resp, det = scored
    acts = [r.action for r in resp]
    out = mandate_attacks(tm, acts, det, ["allow"] * len(tm), np.array([m["amount_inr"] for m in tm], float))
    for name, v in out.items():
        assert sum(v["actions"].values()) == v["n"]
    if "stolen_mandate_replay" in out:
        assert out["stolen_mandate_replay"]["floor_hold_or_block"] == out["stolen_mandate_replay"]["n"]
    if "mandate_gaming" in out:
        assert out["mandate_gaming"]["with_deterministic_floor"] == 0

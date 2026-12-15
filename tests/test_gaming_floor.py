"""G3 probability floor under gamed mandates (report/DEV-SELECTION.md, "2026-12-04 — G3 pre-registration"):
kya/policy.py, the scorer's reason and counterfactual, and the development harness in eval/dev_select.py. Synthetic
features and the small fixture only; no test split is read and the harness is not run on real data."""

from __future__ import annotations

import numpy as np
import pytest

from eval import dev_select as dsel
from kya import policy
from kya.features import feature_names

NAMES = feature_names()


def feats(**over) -> dict[str, float]:
    f = {n: 0.0 for n in NAMES}
    f.update(mandate_present=1, agent_declared=1, mandate_valid=1, mandate_cap_utilisation=0.5,
             mandate_first_payee_txns=0)
    f.update(over)
    return f


CAP, FIRST = feats(mandate_cap_utilisation=0.97), feats(mandate_first_payee_txns=1)


@pytest.fixture
def floor_on(monkeypatch):
    monkeypatch.setattr(policy, "MANDATE_GAMING_P_FLOOR", 0.05)


def test_signal_needs_a_valid_mandate_and_cap_probe_or_first_payee():
    assert policy.mandate_gaming_signal(CAP) == "cap"
    assert policy.mandate_gaming_signal(feats(mandate_cap_utilisation=0.95)) == "cap"
    assert policy.mandate_gaming_signal(FIRST) == "first_payee"
    assert policy.mandate_gaming_signal(feats(mandate_cap_utilisation=0.949)) == ""
    assert policy.mandate_gaming_signal(feats(mandate_cap_utilisation=-1)) == ""
    assert policy.mandate_gaming_signal(feats(mandate_cap_utilisation=0.99, mandate_valid=0)) == ""
    assert policy.mandate_gaming_signal(None) == "" and policy.mandate_gaming_signal({}) == ""


def test_off_by_default_changes_nothing():
    assert policy.MANDATE_GAMING_P_FLOOR == 0.0
    d = policy.decide(0.001, 2_000.0, ["MANDATE_VALID"], features=CAP)
    assert d.action == "allow" and d.p_policy == 0.001 and d.gaming_signal == ""


def test_floor_raises_the_probability_the_policy_acts_on(floor_on):
    d = policy.decide(0.001, 2_000.0, ["MANDATE_VALID"], features=CAP)
    assert (d.action, d.p_policy, d.gaming_signal) == ("step_up", 0.05, "cap")
    assert d.expected_costs == policy.expected_costs(0.05, 2_000.0)
    # below about ₹543 a 5% risk still allows; a higher model estimate is never lowered
    assert policy.decide(0.001, 500.0, ["MANDATE_VALID"], features=FIRST).action == "allow"
    hi = policy.decide(0.3, 2_000.0, ["MANDATE_VALID"], features=CAP)
    assert hi.p_policy == 0.3 and hi.gaming_signal == ""
    # no signal, no features: untouched
    assert policy.decide(0.001, 2_000.0, ["MANDATE_VALID"], features=feats()).action == "allow"
    assert policy.decide(0.001, 2_000.0, ["MANDATE_VALID"]).action == "allow"


def test_per_call_floor_for_harnesses():
    assert policy.decide(0.001, 2_000.0, [], features=CAP, gaming_floor=0.10).p_policy == 0.10
    with pytest.raises(ValueError):
        policy.decide(0.001, 2_000.0, [], features=CAP, gaming_floor=1.5)


def test_floor_cannot_reach_the_waiver(monkeypatch, floor_on):
    monkeypatch.setattr(policy, "MIN_STEP_UP_P", 0.02)
    assert policy.decide(0.001, 2_000.0, ["MANDATE_VALID"], features=CAP).action == "step_up"


def _val_rows():
    from kya_fixtures import sessions, small_dataset
    X, metas, split_of = small_dataset()
    idx = [i for i, m in enumerate(metas) if split_of[m["session_id"]] == "val"]
    events = dict((m["session_id"], e) for m, e in sessions("val"))
    return X[idx], [metas[i] for i in idx], [events[metas[i]["session_id"]] for i in idx]


def test_scoring_and_batch_paths_agree_with_the_floor_on(monkeypatch):
    from eval.run import batch_actions, counterfactual_check
    from kya_fixtures import small_model
    monkeypatch.setattr(policy, "MANDATE_GAMING_P_FLOOR", 0.10)
    model = small_model()
    X, metas, evs = _val_rows()
    batch, p, _ = batch_actions(model, X, metas)
    details = [model.score(e, details=True)[1] for e in evs]
    assert [d["action"] for d in details] == batch
    assert np.allclose([d["p_fraud"] for d in details], p)
    assert all(d["p_policy"] >= d["p_fraud"] for d in details)
    check = counterfactual_check(details)
    assert check["consistent"] == check["with_amount_threshold"]


def test_scorer_says_why_the_floor_applied(floor_on):
    from kya_fixtures import small_model
    model = small_model()
    x = np.array([CAP.get(n, 0.0) for n in model._all], dtype=float)
    pf = model.predict_one(x)["p_fraud"]
    if pf >= 0.05:
        pytest.skip("the small fixture scores this synthetic vector above the floor")
    out = model.decide(x, 2_000.0, ["MANDATE_VALID"])
    assert any("mandate is valid, but this payment takes a mandate money cap to 97%" in r for r in out["reasons"])
    assert out["p_policy"] == 0.05 and out["action"] == "step_up"


# ---- harness, on synthetic rows

def _metas(rows):
    return [dict(is_fraud=fr, amount_inr=a, decision_amount_inr=a, mandate_codes=["MANDATE_VALID"], scenario=sc,
                 session_id=str(i), account_id=f"A{i}") for i, (fr, a, sc) in enumerate(rows)]


def test_gaming_point_counts_the_gaming_slice_and_raised_sessions():
    metas = _metas([(True, 2_000.0, "mandate_gaming"), (True, 300.0, "mandate_gaming"), (False, 2_000.0, "benign")])
    X = np.array([[f[n] for n in NAMES] for f in (CAP, FIRST, CAP)])
    p = np.array([0.001, 0.001, 0.001])
    ref, cand = dsel.gaming_point(p, metas, X, 0.0), dsel.gaming_point(p, metas, X, 0.05)
    assert ref["gaming_n"] == 2 and ref["gaming_allowed"] == 2 and ref["gaming_allowed_share"] == 1.0
    assert cand["gaming_allowed"] == 1 and cand["gaming_actions"] == {"step_up": 1, "allow": 1}
    assert (cand["raised_legit"], cand["raised_fraud"], cand["raised_gaming"]) == (1, 2, 2)
    assert cand["legit_step_up"] == 1 and ref["raised_legit"] == 0


def _view(share, step_up=0.03, fraud_allowed=5, inr=1_000.0, cost=1_000.0, n=100):
    return {"gaming_allowed_share": share, "legit_step_up_rate": step_up, "fraud_allowed": fraud_allowed,
            "fraud_allowed_inr": inr, "cost_total": cost, "n": n}


def _cand(share, **kw):
    return {"val_cv": _view(share, **kw), "train_oof_cv": _view(share, **kw)}


def test_selection_follows_the_preregistered_gate():
    c = {0.0: _cand(0.45), 0.05: _cand(0.19, cost=900.0), 0.10: _cand(0.05, cost=950.0)}
    assert dsel.select_gaming_floor(c) == 0.05 and c[0.05]["qualifies"] and c[0.10]["qualifies"]
    c = {0.0: _cand(0.45), 0.05: _cand(0.20), 0.10: _cand(0.10, step_up=0.051)}
    assert dsel.select_gaming_floor(c) == 0.0
    assert "not under 20%" in c[0.05]["why_not"][0] and "step-up budget" in c[0.10]["why_not"][0]
    c = {0.0: _cand(0.45), 0.05: _cand(0.10, fraud_allowed=6), 0.10: _cand(None)}
    assert dsel.select_gaming_floor(c) == 0.0
    assert any("fraud_allowed increased" in w for w in c[0.05]["why_not"])
    assert c[0.10]["why_not"][0] == "val_cv: no mandate_gaming session"
    c = {0.0: _cand(0.45), 0.05: _cand(0.10, cost=900.0), 0.10: _cand(0.10, cost=900.0)}
    assert dsel.select_gaming_floor(c) == 0.05  # tie goes to the smaller floor


def test_harness_refuses_to_run_without_gaming_in_train_and_val(monkeypatch, tmp_path):
    metas = _metas([(False, 100.0, "benign"), (True, 100.0, "mandate_gaming")])
    split = {"0": "train", "1": "train"}
    monkeypatch.setattr(dsel, "build_dev_dataset", lambda _d: (np.zeros((2, len(NAMES))), metas, split, {}, None))
    monkeypatch.setattr(dsel, "train", lambda *a, **k: pytest.fail("trained without gaming in val"))
    out = dsel.run_gaming_floor(out_json=tmp_path / "g.json", log=lambda _: None)
    assert out["status"] == "not_run" and out["gaming"] == {"train": 1}
    assert not (tmp_path / "g.json").exists()


def test_decision_changes_are_counted_by_tactic():
    metas = _metas([(True, 2_000.0, "mandate_gaming"), (True, 300.0, "mandate_gaming"), (False, 2_000.0, "benign"),
                    (True, 2_000.0, "other")])
    metas[0]["gaming_tactic"], metas[1]["gaming_tactic"] = "cap_probe", "allowlisted_first_payee"
    X = np.array([[f[n] for n in NAMES] for f in (CAP, FIRST, CAP, feats())])
    out = dsel.gaming_decision_changes(np.full(4, 0.001), metas, X, 0.05)
    assert out["cap_probe"] == {"n": 1, "changed": 1, "changes": {"allow->step_up": 1}}
    assert out["allowlisted_first_payee"] == {"n": 1, "changed": 0, "changes": {}}
    assert out["legitimate"]["changed"] == 1 and out["other fraud"] == {"n": 1, "changed": 0, "changes": {}}


def test_harness_records_fingerprint_waiver_and_changes(monkeypatch, tmp_path):
    """A full harness pass with a stubbed scorer: the output carries what the 2026-12-09 entry asks to be reported."""
    rng = np.random.default_rng(0)
    rows = [(i % 2 == 0, 2_000.0, "mandate_gaming" if i % 2 == 0 else "benign") for i in range(80)]
    metas, n = _metas(rows), 80
    split = {str(i): "train" if i < 40 else "val" for i in range(n)}
    X = np.array([[(CAP if i % 2 == 0 else feats())[k] for k in NAMES] for i in range(n)])
    raw = np.clip(rng.uniform(0.05, 0.6, n) + np.array([0.3 * r[0] for r in rows]), 0.01, 0.99)

    class Ref:
        dev_scores = {"val_index": np.arange(40, n), "train_index": np.arange(40), "val_raw": raw[40:],
                      "train_oof_raw": raw[:40]}

    monkeypatch.setattr(dsel, "build_dev_dataset", lambda _d: (X, metas, split, {}, None))
    monkeypatch.setattr(dsel, "train", lambda *a, **k: Ref)
    monkeypatch.setattr(dsel, "data_fingerprint", lambda _d: "f" * 40)
    monkeypatch.setattr(policy, "MIN_STEP_UP_P", 0.02)
    monkeypatch.setattr(policy, "MAX_WAIVED_LOSS_INR", 100.0)
    out = dsel.run_gaming_floor(out_json=tmp_path / "g.json", log=lambda _: None)
    assert (tmp_path / "g.json").exists()
    assert out["data_fingerprint"] == "f" * 40 and out["waiver"] == [0.02, 100.0]
    assert set(out["decision_changes"]) == set(dsel.GAMING_FLOORS)
    assert set(out["decision_changes"][0.05]) == {"val_cv", "train_oof_cv", "val_insample"}

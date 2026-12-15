"""Tests for kya/model.py (and a smoke test of the eval harness) on a small generated dataset."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest

from kya import model as km
from kya.features import feature_names
from kya.schema import ScoreResponse
from kya_fixtures import sessions, small_data, small_dataset, small_model


@pytest.fixture(scope="module")
def m():
    return small_model()


def test_decision_prefix_stops_at_last_txn_initiate():
    evs = [{"type": "page_view"}, {"type": "txn_initiate"}, {"type": "txn_confirm"}, {"type": "txn_initiate"},
           {"type": "txn_confirm"}, {"type": "logout"}]
    assert km.decision_prefix(evs) == evs[:4]
    no_txn = [{"type": "page_view"}, {"type": "logout"}]
    assert km.decision_prefix(no_txn) == no_txn


def test_shap_margin_matches_predict_proba(m):
    """The scoring path takes probabilities from TreeSHAP sums; they must equal the models' own predictions."""
    if not km.HAVE_SHAP:
        pytest.skip("shap not installed")
    X, metas, _ = small_dataset()
    rows = X[:40]
    probs_b, p_b = m.predict_batch(rows)
    for i, x in enumerate(rows):
        one = m.predict_one(x)
        assert np.allclose(one["probs"], probs_b[i], atol=1e-9)
        assert abs(one["p_fraud"] - p_b[i]) < 1e-9


def test_score_returns_contract(m):
    meta, events = sessions("test")[0]
    r = m.score(events)
    assert isinstance(r, ScoreResponse)
    d = r.model_dump()
    assert set(d) == {"agent_class", "trust_score", "action", "reasons", "latency_ms", "review_queue", "expected_costs_inr", "chosen_by", "analyst_counterfactual", "receipt_id", "mandate_check", "class_confidence"}
    assert d["receipt_id"] is None  # only the API appends receipts
    assert set(d["expected_costs_inr"]) == {"allow", "step_up", "hold", "block"}
    assert d["analyst_counterfactual"]["audience"] == "analyst"
    if d["action"] in ("allow", "step_up"):
        assert d["review_queue"] is False
    elif d["action"] == "hold":
        assert d["review_queue"] is True
    assert d["agent_class"] in ("human", "scripted_bot", "llm_agent")
    assert 0 <= d["trust_score"] <= 100
    assert d["action"] in ("allow", "step_up", "hold", "block")
    assert 1 <= len(d["reasons"]) <= 5 and all(s.strip() for s in d["reasons"])
    assert d["latency_ms"] > 0


def test_every_test_decision_has_plain_reasons(m):
    raw_name = re.compile(r"\b(" + "|".join(map(re.escape, feature_names())) + r")\b")
    for meta, events in sessions("test"):
        r = m.score(km.decision_prefix(events))
        assert r.reasons
        for s in r.reasons:
            assert s.strip()
            assert not raw_name.search(s), s           # no raw feature names
            assert not re.search(r"\b[A-Z]+_[A-Z_]+\b", s), s  # no raw reason codes


def test_incremental_matches_batch_score(m):
    for meta, events in sessions("test")[:6]:
        inc = m.session()
        for ev in events:
            r_inc = inc.update(ev)
        r_full = m.score(events)
        assert (r_inc.agent_class, r_inc.action, r_inc.trust_score, r_inc.reasons) == \
               (r_full.agent_class, r_full.action, r_full.trust_score, r_full.reasons)


def test_incremental_scores_every_event_with_reasons(m):
    meta, events = sessions("test")[1]
    inc = m.session()
    for ev in events:
        r = inc.update(ev)
        assert r.reasons and r.action in ("allow", "step_up", "hold", "block")


def test_training_never_reads_test_labels():
    """Scrambling every test label must not change the trained model."""
    X, metas, split_of = small_dataset()
    d = small_data()
    key, hist = km.load_mandate_key(d / "split.json"), km.load_histories(d / "history.json")
    rng = np.random.default_rng(0)
    scrambled = []
    for meta in metas:
        mm = dict(meta)
        if split_of[mm["session_id"]] == "test":
            mm["agent_class"] = str(rng.choice(km.CLASSES))
            mm["is_fraud"] = bool(rng.integers(2))
        scrambled.append(mm)
    a = km.train(X, metas, split_of, mandate_key=key, histories=hist, grid=km.GRID[:1], log=lambda s: None)
    b = km.train(X, scrambled, split_of, mandate_key=key, histories=hist, grid=km.GRID[:1], log=lambda s: None)
    pa, fa = a.predict_batch(X)
    pb, fb = b.predict_batch(X)
    assert np.array_equal(pa, pb) and np.array_equal(fa, fb)


def test_training_is_deterministic():
    X, metas, split_of = small_dataset()
    a = km.train(X, metas, split_of, grid=km.GRID[:1], log=lambda s: None)
    b = km.train(X, metas, split_of, grid=km.GRID[:1], log=lambda s: None)
    assert np.array_equal(a.predict_batch(X)[1], b.predict_batch(X)[1])


def test_save_load_roundtrip(m, tmp_path):
    p = m.save(tmp_path / "m.joblib")
    m2 = km.KYAModel.load(p)
    meta, events = sessions("test")[2]
    a, b = m.score(events), m2.score(events)
    assert (a.agent_class, a.action, a.trust_score, a.reasons) == (b.agent_class, b.action, b.trust_score, b.reasons)


def test_scope_violation_forces_at_least_hold(m):
    x = np.zeros(len(feature_names()))
    out = m.decide(x, 5000.0, ["SCOPE_AMOUNT_EXCEEDED"])
    assert out["action"] in ("hold", "block")
    assert out["reasons"][0].startswith("The amount is above the per-transaction limit")
    assert out["trust_score"] <= 40


def test_bad_signature_blocks(m):
    x = np.zeros(len(feature_names()))
    out = m.decide(x, 100.0, ["MANDATE_BAD_SIGNATURE"])
    assert out["action"] == "block" and out["trust_score"] <= 10


def test_no_payment_means_allow_unless_clearly_fraudulent(m):
    """With no amount at stake every fraud cost is zero: allow, except a session with p_fraud >= 0.9 is stepped up
    (and the reasons say why)."""
    from kya.policy import NO_AMOUNT_STEP_UP_P

    for meta, events in sessions("test"):
        if meta["txn_count"] == 0:
            r, d = m.score(events, details=True)
            if d["p_fraud"] >= NO_AMOUNT_STEP_UP_P:
                assert r.action == "step_up" and d["guard"] == "RISKY_SESSION_NO_AMOUNT"
                assert any("No payment is at stake yet" in s for s in r.reasons)
                assert r.trust_score <= 70
            else:
                assert r.action == "allow"
                if d["p_fraud"] >= 0.5:
                    assert any("no payment is at stake" in s for s in r.reasons)


def test_score_ignores_events_after_the_decision_point(m):
    """score() on a complete log equals score() on decision_prefix(log): the cut the model was evaluated at."""
    n = 0
    for meta, events in sessions("test"):
        pre = km.decision_prefix(events)
        if len(pre) == len(events):
            continue
        a, b = m.score(events), m.score(pre)
        assert (a.agent_class, a.action, a.trust_score, a.reasons) == (b.agent_class, b.action, b.trust_score,
                                                                        b.reasons)
        n += 1
    assert n > 10


def test_incremental_equals_score_on_every_prefix(m):
    meta, events = next((me, ev) for me, ev in sessions("test") if me["txn_count"] >= 1)
    inc = m.session()
    for i, ev in enumerate(events):
        r = inc.update(ev)
        if i % 7 == 0 or i == len(events) - 1:
            full = m.score(events[: i + 1])
            assert (r.agent_class, r.action, r.trust_score, r.reasons) == \
                   (full.agent_class, full.action, full.trust_score, full.reasons)


def test_calibrated_p_fraud_is_smooth_and_monotone(m):
    raw = km._sigmoid(np.linspace(-12, 12, 2001))  # evenly spaced in logit, where the calibrator works
    p = m._calibrate2(raw)
    assert np.all(np.diff(p) >= -1e-12)  # monotone
    assert len(np.unique(np.round(p, 6))) > 200  # smooth, not a few-level step function


def test_platt_logit_is_increasing_and_fits_the_rate():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0.001, 0.999, 4000)
    y = (rng.uniform(size=raw.size) < raw).astype(float)  # raw is already calibrated
    c = km.PlattLogit().fit(raw, y)
    assert 0.7 < c.a_ < 1.3 and abs(c.b_) < 0.3
    grid = np.linspace(0.01, 0.99, 50)
    assert np.all(np.diff(c.predict(grid)) > 0)
    flat = km.PlattLogit().fit(raw, np.zeros_like(raw))  # one class only: falls back to the raw score
    assert flat.a_ == 1.0 and flat.b_ == 0.0


def test_trust_never_contradicts_the_action(m):
    for meta, events in sessions("test"):
        r = m.score(events)
        assert r.trust_score <= {"allow": 100, "step_up": 70, "hold": 40, "block": 10}[r.action]


def test_reasons_never_name_another_majority_class(m):
    from eval.run import reason_class_conflicts

    rs = [m.score(ev) for _, ev in sessions("test")]
    assert reason_class_conflicts(rs) == 0
    # the stage-2 class-probability reason uses the calibrated probabilities, not stage 2's raw inputs
    x = np.zeros(len(feature_names()))
    out = m.decide(x, 0.0, [])
    for text in out["reasons"]:
        for who, pct in re.findall(r"Behaviour pattern of (a human session|a scripted bot|an LLM agent) "
                                   r"\((\d+)% likely\)", text):
            cls = {"a human session": "human", "a scripted bot": "scripted_bot", "an LLM agent": "llm_agent"}[who]
            assert abs(int(pct) - round(100 * out["class_probs"][cls])) <= 1


def test_feature_phrase_is_plain():
    assert km.feature_phrase("webdriver_flag", 1.0, 0.0, True) == \
        "Browser reports it is controlled by automation software"
    s = km.feature_phrase("key_flight_mean_ms", 3.0, 210.0, True)
    assert s == "Average time between key presses: 3 ms (typical human session: 210 ms)"
    assert "not observed" in km.feature_phrase("key_flight_mean_ms", -1.0, 210.0, True)
    for name in feature_names():
        assert name in km.FEATURE_TEXT  # every feature has a plain label


def test_score_rejects_empty(m):
    with pytest.raises(ValueError):
        m.score([])


def test_eval_harness_smoke(tmp_path):
    """eval.run end to end on the small dataset (no ablations), writing to a temp dir."""
    from eval.run import run

    d = small_data()
    res = run(data_dir=d, model_path=tmp_path / "m.joblib", out_json=tmp_path / "r.json",
              out_md=tmp_path / "R.md", samples_path=tmp_path / "s.json", ablations={}, latency_repeats=1)
    assert res["reasons"]["share"] == 1.0
    assert res["dataset"]["test_accounts_in_train"] == 0
    assert res["dataset"]["unseen_frameworks_in_train"] == []
    assert res["batch_vs_scoring_path"]["action_agreement"] == 1.0
    md = (tmp_path / "R.md").read_text()
    assert "Results summary table" in md and "not attempted" in md
    data = json.loads((tmp_path / "r.json").read_text())
    assert data["latency"]["score_full_session"]["runs"] > 0
    samples = json.loads((tmp_path / "s.json").read_text())["sessions"]
    assert {s["key"] for s in samples} <= {"human", "bot", "legit_agent", "malicious_agent"} and samples


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_score_refuses_non_finite_amounts(m, bad):
    """score() skips schema validation for dict input, so the policy itself must refuse NaN / inf amounts
    instead of returning 'allow'."""
    evs = [{"session_id": "s", "account_id": "ACC0001", "ts_ms": 1, "type": "page_view", "page": "transfer"},
           {"session_id": "s", "account_id": "ACC0001", "ts_ms": 2, "type": "txn_initiate", "page": "transfer",
            "amount_inr": bad, "payee_id": "PAYX", "payee_new": True}]
    with pytest.raises(ValueError):
        m.score(evs)


def test_counterfactual_never_exceeds_a_valid_mandates_limit(m):
    """A session paying inside a valid mandate never gets an analyst threshold above what the mandate still allows."""
    from kya.model import decision_prefix

    checked = 0
    for _, events in sessions():
        resp = m.score(events)
        cf, slip = resp.analyst_counterfactual, resp.mandate_check
        if cf is None or cf.allow_max_amount_inr is None or slip is None or slip.status not in ("valid", "verified"):
            continue
        prefix = decision_prefix(events)
        st = m.new_state(prefix[0]["account_id"])
        amount = 0.0
        for ev in prefix:
            st.update(ev)
            if ev["type"] == "txn_initiate":
                amount += float(ev.get("amount_inr") or 0.0)
        if st.mandate_headroom is None:
            continue
        last, head, _ = st.mandate_headroom
        assert cf.allow_max_amount_inr <= amount - last + head + 0.01
        checked += 1
    assert checked > 0


def test_reasons_skip_features_with_nothing_to_say():
    from kya.features import MISSING
    from kya.model import no_signal

    assert no_signal("mandate_scope_violations", 0.0, 0.0)  # "0 (typical human session: 0)"
    assert not no_signal("mandate_scope_violations", 2.0, 0.0)
    assert no_signal("dom_to_action_ms", MISSING, 3610.0)  # "not observed"

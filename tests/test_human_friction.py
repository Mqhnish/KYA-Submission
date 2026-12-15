"""Synthetic checks for the optional human friction experiment."""
import copy
import json

import numpy as np
import pytest

from eval import human_friction as hf
from kya import model
from kya_fixtures import small_dataset, small_model


def test_gate_precedes_ranking_and_breaks_ties():
    def row(n, cost=100, fraud=1):
        return dict(cv_non_allow=n, cost=cost, fraud_allowed=fraud)

    rows = dict(reference=row(5), A5=row(1, fraud=2), A10=row(1, 100.00001), B=row(4), C=row(4))
    assert hf.select(rows) == "B"
    rows["A20"] = row(4)
    assert hf.select(rows) == "A20"
    rows["reference"] = row(4)
    assert hf.select(rows) == "reference"


def test_participants_are_held_out_together():
    metas = [dict(source="consented_human", participant=i) for i in range(9) for _ in range(i + 1)]
    metas.append(dict(source="simulated_human"))
    held = list(hf.folds(metas))
    assert len(held) == 5
    assert sorted(np.concatenate(held)) == list(range(len(metas) - 1))
    for i in range(9):
        assert sum(any(metas[j]["participant"] == i for j in fold) for fold in held) == 1


def test_refuse_mixed_bundle_before_build(tmp_path):
    (tmp_path / "split.json").write_text(json.dumps({"sessions": {"test": ["reserved"]}}))
    with pytest.raises(ValueError, match="development"):
        hf.compare(tmp_path, {})


def test_card_history_only_changes_recorded_amounts():
    history = {"HUM001": {"transactions": [{"amount_inr": 1, "payee_id": "saved"} for _ in range(6)]},
               "HUM002": {"transactions": []}, "ACC0003": {"transactions": [{"amount_inr": 1}]}}
    other = copy.deepcopy(history)
    for h in history, other:
        hf.card_history(h, ["P01", "P02"])
    assert other == history
    for i, t in enumerate(history["HUM001"]["transactions"]):
        assert t["amount_inr"] in range(*hf.RANGES[i % 3])
        assert t["payee_id"] == "saved"
    assert history["ACC0003"]["transactions"] == [{"amount_inr": 1}]
    assert history["HUM002"]["transactions"] == []


def test_balancing_and_weighted_calibration():
    src = np.array(["simulated_human"] * 6 + ["real_agent"] + ["consented_human"] * 2)
    weights = model.balanced_calibration_weights(src)
    np.testing.assert_array_equal(weights, [1] * 7 + [3, 3])
    with pytest.raises(ValueError):
        model.balanced_calibration_weights(src[:7])
    x = np.linspace(0.1, 0.9, len(src))
    y = np.array([0, 0, 1, 0, 1, 1, 1, 0, 0])
    repeat = weights.astype(int)
    a = model.fit_risk_calibrator("beta_pooled", x, y, weights)
    b = model.fit_risk_calibrator("beta_pooled", x.repeat(repeat), y.repeat(repeat))
    np.testing.assert_allclose(a.predict(x), b.predict(x), atol=1e-6)


def test_default_matches_and_both_stages_weight_training_folds(monkeypatch):
    X, metas, split = small_dataset()
    base = small_model()
    rows = [dict(m) for m in metas]
    tr = [i for i, m in enumerate(rows) if split[m["session_id"]] == "train"]
    for i, source in zip(tr, ["consented_human", "real_agent"]):
        rows[i]["source"] = source
    options = dict(fixed_spec=base.info, log=lambda *_: None)
    uniform = model.train(X, rows, split, **options)
    for a, b in zip(base.predict_batch(X), uniform.predict_batch(X)):
        np.testing.assert_array_equal(a, b)
    calls = []
    factory = model._hgb

    def instrument(params):
        tree = factory(params)
        fit = tree.fit

        def capture(x, y, sample_weight=None):
            calls.append((x.shape[1], np.array(sample_weight)))
            return fit(x, y, sample_weight=sample_weight)

        tree.fit = capture
        return tree

    monkeypatch.setattr(model, "_hgb", instrument)
    model.train(X, rows, split, recorded_weight=5, **options)
    for width in (X.shape[1], X.shape[1] + 3):
        samples = [w for n, w in calls if n == width]
        assert len(samples) == 1 + model.OOF_FOLDS
        np.testing.assert_array_equal(samples[0], [5, 5] + [1] * (len(tr) - 2))
        assert sum((s == 5).sum() for s in samples[1:]) == 2 * (model.OOF_FOLDS - 1)


def test_export_skips_unparseable_holdout_before_decoding(tmp_path):
    ids = {"train": ["a"], "val": ["b"], "test": ["c"]}
    (tmp_path / "split.json").write_text(json.dumps(dict(sessions=ids, accounts=ids, counts={},
                                                         recorded_participants={"P01": "test"})))
    (tmp_path / "registry.json").write_text("{}")
    (tmp_path / "history.json").write_text('{"a": {}, "c": {}}')
    (tmp_path / "sessions.jsonl").write_text(
        '{"meta":{"session_id":"a"},"events":[]}\n'
        '{"meta":{"session_id":"c"},"events":invalid}\n'
        '{"meta":{"session_id":"b"},"events":[]}\n')
    dev = tmp_path / "dev"
    hf.export_dev(tmp_path, dev)
    assert json.loads((dev / "history.json").read_text()) == {"a": {}}
    assert json.loads((dev / "split.json").read_text())["recorded_participants"] == {}
    rows = [json.loads(s) for s in (dev / "sessions.jsonl").read_text().splitlines()]
    assert [r["meta"]["session_id"] for r in rows] == ["a", "b"]

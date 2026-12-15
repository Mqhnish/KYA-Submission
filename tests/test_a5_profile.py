"""Saved A5-cap100, using synthetic development inputs and temporary receipts."""
import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eval.run import batch_actions, counterfactual_check
from kya import model, policy
from kya.api import create_app
from kya.receipts import verify
from kya_fixtures import small_dataset, small_model


def test_separate_cli_paths(monkeypatch):
    calls = []
    monkeypatch.setattr(model, "train_from_data", lambda data, out, **kw: calls.append((out, kw["a5_cap100"])))
    model.main([])
    model.main(["--a5-cap100", "--data", "dev"])
    assert calls == [(model.MODEL_PATH, False), (model.A5_MODEL_PATH, True)]
    assert model.A5_MODEL_PATH != model.MODEL_PATH


def test_refuse_frozen_output_or_mixed_data(tmp_path):
    with pytest.raises(ValueError, match="separate output"):
        model.train_from_data(tmp_path, a5_cap100=True)
    (tmp_path / "split.json").write_text('{"sessions":{"test":["reserved"]}}')
    with pytest.raises(ValueError, match="development-only"):
        model.train_from_data(tmp_path, None, a5_cap100=True)
    with pytest.raises(ValueError, match="beta_pooled"):
        model.train_from_data(tmp_path, None, a5_cap100=True, risk_calibration="platt_val")


def test_saved_profile_covers_batch_api_stream_and_receipts(tmp_path, monkeypatch):
    X, metas, split = small_dataset()
    idx = [i for i, m in enumerate(metas) if split[m["session_id"]] in ("train", "val")]
    rows = [dict(metas[i], source="synthetic_bot") for i in idx]
    (tmp_path / "split.json").write_text('{"sessions":{},"accounts":{}}')
    (tmp_path / "history.json").write_text("{}")
    path = tmp_path / "a5.joblib"
    dataset = X[idx], rows, {m["session_id"]: split[m["session_id"]] for m in rows}
    with pytest.raises(ValueError, match="consented humans"):
        model.train_from_data(tmp_path, path, dataset=dataset, a5_cap100=True)
    train = [m for m in rows if split[m["session_id"]] == "train"]
    train[0]["source"], train[1]["source"] = "consented_human", "real_agent"
    model.train_from_data(tmp_path, path, dataset=dataset, a5_cap100=True)
    fitted = model.KYAModel.load(path)
    assert fitted.info["recorded_weight"] == 5 and fitted.info["risk_calibration"] == "beta_pooled"
    assert fitted.waiver == dict(min_step_up_p=.01, max_waived_loss_inr=100)
    assert small_model().waiver == {}
    assert policy.decide(.005, 20000).action == "step_up"
    # Hold risk fixed to exercise the exact boundary, independent of synthetic fit quality.
    monkeypatch.setattr(fitted, "_calibrate2", lambda raw: np.full(len(raw), .005))
    cases = [dict(decision_amount_inr=amount, mandate_codes=codes) for amount, codes in
             [(20000, []), (20001, []), (20000, ["AFA_REQUIRED"]), (20000, ["MANDATE_BAD_SIGNATURE"])]]
    actions = batch_actions(fitted, X[:4], cases)[0]
    assert actions == ["allow", "step_up", "step_up", "block"]
    details = [fitted.decide(x, m["decision_amount_inr"], m["mandate_codes"]) for x, m in zip(X, cases)]
    assert [d["action"] for d in details] == actions
    assert counterfactual_check(details, **fitted.waiver)["consistent"] == 2
    log = tmp_path / "receipts.jsonl"
    app = create_app(fitted, receipts=log)
    event = dict(session_id="demo", account_id="dummy", ts_ms=1, page="transfer",
                 type="txn_initiate", amount_inr=20000, payee_id="shop")
    with TestClient(app) as client:
        for endpoint, extra in [("/score", {}), ("/score/stream", {"session_id": "demo", "reset": True})]:
            result = client.post(endpoint, json=dict(events=[event], **extra), headers={"X-KYA-Role": "analyst"})
            assert result.status_code == 200
            assert result.json()["action"] == "allow"
            assert "₹100" in str(result.json()["reasons"])
            assert result.json()["analyst_counterfactual"]["allow_max_amount_inr"] == pytest.approx(20000)
    assert verify(log, app.state.receipts.verify_key).ok
    entries = [json.loads(line)["body"]["model"] for line in log.read_text().splitlines()]
    assert len(entries) == 2
    assert all(e["profile"] == "A5-cap100" and e["step_up_waiver"] == fitted.waiver for e in entries)


def test_counterfactual_ignores_mandate_codes_when_rules_are_off():
    X, _, _ = small_dataset()
    m = copy.copy(small_model())  # small_model() is cached and shared, so never change it in place
    m.use_mandate_rules = False
    with_codes = m.decide(X[0], 20000, ["MANDATE_BAD_SIGNATURE"])
    without = m.decide(X[0], 20000, [])
    assert with_codes["action"] == without["action"]
    assert with_codes["analyst_counterfactual"] == without["analyst_counterfactual"]

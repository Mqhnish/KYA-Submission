"""Full-pipeline cross-fitting (eval/dev_crossfit.py) on the fixture: fold provenance, isolation of each outer
fold's whole pipeline from its evaluated accounts, missing classes, and every development session scored once."""

from __future__ import annotations

import copy
import functools

import numpy as np
import pytest

from eval import dev_crossfit as cf
from eval.dev_select import build_dev_dataset
from kya.model import GRID
from kya_fixtures import small_data

K = 3  # outer folds on the small fixture
CAL = "beta_pooled"


@functools.lru_cache(maxsize=1)
def dev():
    X, metas, split_of, histories, key = build_dev_dataset(small_data())
    return X, metas, split_of, histories, key


def _roles(metas, split_of, k=0):
    return cf.fold_roles(metas, split_of, cf.outer_folds(metas, K), k)


def test_harness_sees_no_test_sessions_and_roles_partition_the_data():
    X, metas, split_of, _, _ = dev()
    assert {split_of[m["session_id"]] for m in metas} == {"train", "val"}
    groups = cf.outer_folds(metas, K)
    assert set(groups) == set(range(K))
    for k in range(K):
        r = cf.fold_roles(metas, split_of, groups, k)
        stacked = np.vstack([r[name] for name in cf.ROLES]).astype(int)
        assert (stacked.sum(axis=0) == 1).all()  # every session has exactly one role in every fold
    acc = np.array([m["account_id"] for m in metas])
    for a in set(acc):
        assert len(set(groups[acc == a])) == 1  # an account never spans outer groups


def test_fold_roles_refuse_test_sessions():
    X, metas, split_of, _, _ = dev()
    leaked = dict(split_of)
    leaked[metas[0]["session_id"]] = "test"
    with pytest.raises(ValueError, match="test sessions"):
        cf.fold_roles(metas, leaked, cf.outer_folds(metas, K), 0)


def test_provenance_is_disjoint_and_detects_overlap():
    X, metas, split_of, _, _ = dev()
    for k in range(K):
        prov = cf.provenance(metas, _roles(metas, split_of, k))
        assert set(prov) == set(cf.ROLES) and all(v["accounts"] > 0 for v in prov.values())
    r = _roles(metas, split_of, 0)
    bad = dict(r)
    bad["stage_fit"] = r["stage_fit"] | r["evaluate"]
    with pytest.raises(AssertionError, match="evaluated accounts also used for stage_fit"):
        cf.provenance(metas, bad)


def _perturb_evaluated(X, metas, roles, seed=7):
    """Change every label, amount and feature value of the evaluated accounts' sessions."""
    rng = np.random.default_rng(seed)
    X2, metas2 = X.copy(), copy.deepcopy(metas)
    ev = np.flatnonzero(roles["evaluate"])
    X2[ev] = rng.normal(size=(len(ev), X.shape[1])) * 50
    classes = ["human", "scripted_bot", "llm_agent"]
    for i in ev:
        m = metas2[i]
        m["is_fraud"] = not m["is_fraud"]
        m["agent_class"] = classes[(classes.index(m["agent_class"]) + 1) % 3]
        m["amount_inr"] = m["decision_amount_inr"] = float(rng.uniform(1, 90_000))
        m["mandate_codes"] = ["MANDATE_SIGNATURE_INVALID"]
    return X2, metas2


def test_evaluated_accounts_cannot_change_the_pipeline_that_scores_them():
    """Dependency trace (remediation F05): rewrite the labels, amounts, codes and features of fold 0's evaluated
    sessions; the pipeline fitted for fold 0 scores fold 0's original rows identically."""
    X, metas, split_of, histories, key = dev()
    r = _roles(metas, split_of, 0)
    ev = np.flatnonzero(r["evaluate"])
    a = cf.fit_fold(X, metas, split_of, r, CAL, histories=histories, key=key, grid=GRID[:1])
    X2, metas2 = _perturb_evaluated(X, metas, r)
    b = cf.fit_fold(X2, metas2, split_of, r, CAL, histories=histories, key=key, grid=GRID[:1])
    pa, pb = a.predict_batch(X[ev]), b.predict_batch(X[ev])
    assert np.array_equal(pa[0], pb[0]) and np.array_equal(pa[1], pb[1])
    assert a.info["risk_floor"] == b.info["risk_floor"]


def test_the_trace_has_power_fitting_accounts_do_change_the_pipeline():
    X, metas, split_of, histories, key = dev()
    r = _roles(metas, split_of, 0)
    ev = np.flatnonzero(r["evaluate"])
    a = cf.fit_fold(X, metas, split_of, r, CAL, histories=histories, key=key, grid=GRID[:1])
    # perturb the sessions that fold 0's pipeline is fitted on (its stage_fit role) instead of the evaluated ones
    X2, metas2 = _perturb_evaluated(X, metas, {"evaluate": r["stage_fit"]})
    b = cf.fit_fold(X2, metas2, split_of, r, CAL, histories=histories, key=key, grid=GRID[:1])
    assert not np.array_equal(a.predict_batch(X[ev])[1], b.predict_batch(X[ev])[1])


def test_missing_class_or_fraud_label_fails_with_the_fold_and_role():
    X, metas, split_of, _, _ = dev()
    r = _roles(metas, split_of, 1)
    no_llm = dict(r)
    no_llm["tune_and_calibrate"] = r["tune_and_calibrate"] & np.array([m["agent_class"] != "llm_agent" for m in metas])
    with pytest.raises(ValueError, match="outer fold 1: tune_and_calibrate .* lacks llm_agent"):
        cf.check_partition(metas, no_llm, 1)
    no_fraud = dict(r)
    no_fraud["stage_fit"] = r["stage_fit"] & np.array([not m["is_fraud"] for m in metas])
    with pytest.raises(ValueError, match="outer fold 1: stage_fit .* lacks is_fraud=True"):
        cf.check_partition(metas, no_fraud, 1)
    cf.check_partition(metas, r, 1)  # the real roles have everything


def test_crossfit_scores_every_development_session_once_and_summarises():
    X, metas, split_of, histories, key = dev()
    out = cf.crossfit(X, metas, split_of, histories=histories, key=key, calibrations=(CAL,), k=K, grid=GRID[:1],
                      log=lambda s: None)
    pred = out["pred"][CAL]
    assert not np.isnan(pred["p_fraud"]).any() and len(pred["folds"]) == K
    assert np.allclose(pred["probs"].sum(axis=1), 1.0)
    assert ((pred["p_fraud"] >= 1e-4 - 1e-12) & (pred["p_fraud"] <= 1 - 1e-3 + 1e-12)).all()
    s = cf.summarise(pred, metas, split_of, waiver=(0.02, 100.0))
    assert s["all"]["n"] == len(metas) == s["val"]["n"] + s["train"]["n"]
    assert {"reference_policy", "waiver_policy", "class_macro_f1", "fraud_brier"} <= set(s["val"])
    assert s["all"]["reference_policy"]["n"] == len(metas)


def test_calibration_only_views_match_dev_select_shape():
    X, metas, split_of, histories, key = dev()
    out = cf.calibration_only(X, metas, split_of, histories=histories, key=key, calibrations=(CAL,),
                              waiver=(0.02, 100.0), grid=GRID[:1])
    assert set(out[CAL]) == {"val_cv", "train_oof_cv", "val_insample"}
    n_val = sum(split_of[m["session_id"]] == "val" for m in metas)
    assert out[CAL]["val_cv"]["reference_policy"]["n"] == n_val
    assert "waiver_policy" in out[CAL]["train_oof_cv"]

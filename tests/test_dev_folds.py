"""Stage-1 candidates behind kya.model's class_method option, and the development-only unseen-framework folds."""

import numpy as np
import pytest

from kya_fixtures import small_data, small_dataset, small_model

import kya.model as km
from eval import dev_folds, dev_select
from eval.run import rule_class
from kya.features import FEATURE_GROUPS, feature_names


def _train(method, **kw):
    d = small_data()
    X, metas, split_of = small_dataset()
    return km.train(X, metas, split_of, grid=km.GRID[:1], class_method=method, log=lambda s: None,
                    mandate_key=km.load_mandate_key(d / "split.json"), histories=km.load_histories(d / "history.json"),
                    **kw)


def test_default_class_method_is_the_reference_and_fit_stage1_reproduces_it():
    ref = small_model()
    assert km.DEFAULT_CLASS_METHOD == "reference"
    assert "class_method" not in ref.info and not hasattr(ref, "class_blend")
    X, metas, split_of = small_dataset()
    split = np.array([split_of[m["session_id"]] for m in metas])
    y1 = np.array([km.CLASSES.index(m["agent_class"]) for m in metas])
    acc = np.array([m["account_id"] for m in metas])
    s1 = km.fit_stage1(X, feature_names(), y1, acc, split == "train", split == "val", grid=km.GRID[:1], oof=False,
                       log=lambda s: None)
    assert np.array_equal(s1["stage1"].predict_proba(X), ref.stage1.predict_proba(X))
    assert np.allclose(km.calibrate_classes(s1["cal1"], ref.stage1.predict_proba(X)), ref.predict_batch(X)[0])


def test_unknown_class_method_is_rejected():
    with pytest.raises(ValueError):
        _train("nope")


def test_rule_onehot_matches_the_eval_rule_classifier():
    X, _, _ = small_dataset()
    names = feature_names()
    oh = km.rule_class_onehot(X)
    assert np.allclose(oh.sum(axis=1), 1.0)
    assert [km.CLASSES[i] for i in oh.argmax(axis=1)] == [rule_class(x, names) for x in X]


def test_rule_blend_changes_only_the_class_probabilities():
    X, metas, _ = small_dataset()
    ref, cand = small_model(), _train("rule_blend")
    assert cand.info["class_method"] == "rule_blend" and cand.class_blend == km.RULE_BLEND_WEIGHT
    p_ref, r_ref = ref.predict_batch(X)
    p_c, r_c = cand.predict_batch(X)
    assert np.array_equal(r_ref, r_c)  # p_fraud, so every action, is unchanged
    assert np.allclose(p_c, 0.75 * p_ref + 0.25 * km.rule_class_onehot(X))
    # the single-row scoring path applies the same mix
    from kya_fixtures import sessions

    meta, events = sessions("val")[0]
    resp, det = cand.score(events, details=True)
    row = [i for i, m in enumerate(metas) if m["session_id"] == meta["session_id"]][0]
    assert resp.agent_class == km.CLASSES[int(p_c[row].argmax())]
    assert det["p_fraud"] == pytest.approx(ref.score(events, details=True)[1]["p_fraud"])


def test_fw_prune_uses_training_rows_only_and_drops_k_features():
    X, metas, split_of = small_dataset()
    cand = _train("fw_prune")
    extra = cand.info["class_excluded_extra"]
    excluded = {f for g in km.CLASS_EXCLUDED_GROUPS for f in FEATURE_GROUPS[g]}
    assert len(extra) == km.FW_PRUNE_K and not set(extra) & excluded
    # changing every non-train row (features and framework labels) must not change the pruned set
    X2 = X.copy()
    metas2 = [dict(m) for m in metas]
    for i, m in enumerate(metas2):
        if split_of[m["session_id"]] != "train":
            X2[i] = np.random.default_rng(i).uniform(-1, 50, X.shape[1])
            m["framework"] = "made_up"
    again = km.train(X2, metas2, split_of, grid=km.GRID[:1], class_method="fw_prune", log=lambda s: None)
    assert again.info["class_excluded_extra"] == extra


def test_regularised_uses_its_own_grid_and_still_scores():
    from kya_fixtures import sessions

    cand = _train("regularised")
    assert cand.info["stage1_params"] == km.REGULARISED_GRID[0]
    resp = cand.score(sessions("val")[0][1])
    assert resp.reasons and resp.agent_class in km.CLASSES


def test_folds_hold_out_accounts_and_the_framework():
    X, metas, split_of, _, _ = dev_select.build_dev_dataset(small_data())
    assert {split_of[m["session_id"]] for m in metas} == {"train", "val"}
    groups = dev_folds.account_groups(metas)
    acc = np.array([m["account_id"] for m in metas])
    fw = np.array([m["framework"] for m in metas])
    frameworks = dev_folds.heldout_frameworks(metas)
    assert frameworks and not any(f.startswith("human") for f in frameworks)
    for held in [None] + frameworks:
        seen = np.zeros(len(metas), int)
        for k, tr, va, ev in dev_folds.fold_masks(metas, groups, held):
            seen += ev
            assert not (tr & va).any() and not ((tr | va) & ev).any()
            assert not set(acc[tr | va]) & set(acc[ev])           # accounts disjoint from the evaluation part
            assert not set(acc[tr]) & set(acc[va])                # inner validation is account-disjoint too
            if held is not None:
                assert held not in set(fw[tr | va])               # the framework is unseen in fit and tuning
        assert (seen == 1).all()                                  # each session evaluated exactly once per view


def _summ(lofo, rec, indist, a_in=10, a_lofo=60):
    fws = ("a", "b")
    return {"lofo_macro_f1": dict(zip(fws, lofo)), "mean_lofo_macro_f1": float(np.mean(lofo)),
            "heldout_recall": dict(zip(fws, rec)), "indist_macro_f1": indist,
            "assistive_as_human_indist": a_in, "assistive_as_human_lofo_sum": a_lofo}


def test_selection_rule():
    ref = _summ((0.90, 0.90), (0.80, 0.80), 0.95)
    summary = {
        "reference": ref,
        "good": _summ((0.92, 0.91), (0.81, 0.79), 0.947),
        "tied_better_indist": _summ((0.919, 0.9105), (0.80, 0.80), 0.951),
        "one_framework_worse": _summ((0.95, 0.95), (0.95, 0.77), 0.95),
        "hurts_overall": _summ((0.95, 0.95), (0.9, 0.9), 0.94),
        "too_small": _summ((0.903, 0.903), (0.8, 0.8), 0.95),
        "assistive": _summ((0.95, 0.95), (0.9, 0.9), 0.95, a_in=9),
    }
    sel = dev_folds.select(summary)
    assert sel["qualifiers"] == ["tied_better_indist", "good"]
    assert any("held-out recall on b" in w for w in sel["why_not"]["one_framework_worse"])
    assert any("in-distribution" in w for w in sel["why_not"]["hurts_overall"])
    assert any("gain" in w for w in sel["why_not"]["too_small"])
    assert any("assistive" in w for w in sel["why_not"]["assistive"])


def test_combination_check_compares_against_the_reference():
    base = {k: 10.0 for k in dev_folds.COMBO_KEYS}
    combo = {"reference": {"platt_val": {"val_cv": dict(base), "train_oof_cv": dict(base)}},
             "x": {"platt_val": {"val_cv": dict(base, cost_total=9.0), "train_oof_cv": dict(base, legit_block=11.0)}}}
    ok, why = dev_folds.combination_ok(combo, "x")
    assert not ok and why == ["train_oof_cv legit_block 11 > reference 10"]

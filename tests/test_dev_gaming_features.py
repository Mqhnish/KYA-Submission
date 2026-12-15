"""M4: the gaming feature table counts the G3 signals and leaves -1 values out."""

from __future__ import annotations

import numpy as np
import pytest

from eval.dev_gaming_features import LEGIT, gaming_feature_table, render
from kya.features import feature_names

NAMES = feature_names()


def row(**vals):
    r = np.full(len(NAMES), -1.0)
    for k, v in vals.items():
        r[NAMES.index(k)] = v
    return r


def fixture():
    rows, metas = [], []

    def add(i, split, label, scenario, tactic, **vals):
        rows.append(row(mandate_present=1, mandate_valid=1, **vals))
        metas.append({"session_id": f"s{i}", "label": label, "scenario": scenario, "gaming_tactic": tactic,
                      "_split": split})

    add(0, "val", "legitimate", "legit_in_mandate", None, mandate_cap_utilisation=0.5, mandate_first_payee_txns=0)
    add(1, "val", "legitimate", "legit_bill_pay", None, mandate_cap_utilisation=0.6, mandate_first_payee_txns=1)
    add(2, "val", "fraudulent", "mandate_gaming", "cap_probe", mandate_cap_utilisation=0.97,
        mandate_first_payee_txns=0)
    add(3, "val", "fraudulent", "mandate_gaming", "expiry_burst", mandate_cap_utilisation=0.8,
        mandate_first_payee_txns=0, mandate_expiry_left_frac=0.0)
    add(4, "train", "fraudulent", "mandate_gaming", "allowlisted_first_payee", mandate_cap_utilisation=0.6,
        mandate_first_payee_txns=1)
    split_of = {m["session_id"]: m.pop("_split") for m in metas}
    return np.array(rows), metas, split_of


def test_signals_and_counts():
    X, metas, split_of = fixture()
    t = gaming_feature_table(X, metas, split_of)
    v = t["val"]
    assert v[LEGIT]["n"] == 2 and v[LEGIT]["signals"]["first_payee_under_mandate"] == 1
    assert v["cap_probe"]["signals"]["cap_utilisation_ge_0.95"] == 1
    assert v["expiry_burst"]["signals"]["either (G3 floor fires)"] == 0
    assert t["train"]["allowlisted_first_payee"]["signals"]["first_payee_under_mandate"] == 1
    assert v["salami"]["n"] == 0 and v["salami"]["features"]["mandate_cap_utilisation"] is None


def test_minus_one_is_not_a_value():
    X, metas, split_of = fixture()
    v = gaming_feature_table(X, metas, split_of)["val"]
    # only one legitimate session has an expiry value: none, both are -1
    assert v[LEGIT]["features"]["mandate_expiry_left_frac"] is None
    assert v["expiry_burst"]["features"]["mandate_expiry_left_frac"] == [0.0, 0.0, 0.0]
    assert "| cap_probe | 1 |" in render(gaming_feature_table(X, metas, split_of))


def test_refuses_test_split():
    X, metas, split_of = fixture()
    split_of["s0"] = "test"
    with pytest.raises(ValueError):
        gaming_feature_table(X, metas, split_of, splits=("train", "val", "test"))

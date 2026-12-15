"""M5 (G8): scoring loads data/registry.json and the data fingerprint covers it."""

from __future__ import annotations

import shutil

import numpy as np

from kya.features import feature_names
from kya.model import data_fingerprint, load_registry
from kya.registry import AgentRegistry
from kya_fixtures import sessions, small_data, small_dataset, small_model

REGISTRY_SCENARIOS = ("revoked_agent", "agent_key_mismatch", "low_reputation_agent")


def test_load_registry_missing_file_is_none(tmp_path):
    assert load_registry(tmp_path / "registry.json") is None


def test_load_registry_reads_generated_file():
    reg = load_registry(small_data() / "registry.json")
    assert isinstance(reg, AgentRegistry) and reg.agents and reg.operators


def test_fingerprint_covers_registry_only_when_present(tmp_path):
    for name in ("sessions.jsonl", "split.json", "history.json"):
        shutil.copy(small_data() / name, tmp_path / name)
    without = data_fingerprint(tmp_path)
    # same three files hashed as before the registry existed
    assert without == data_fingerprint(tmp_path)
    shutil.copy(small_data() / "registry.json", tmp_path / "registry.json")
    with_reg = data_fingerprint(tmp_path)
    assert with_reg != without
    (tmp_path / "registry.json").write_text("{}", encoding="utf-8")
    assert data_fingerprint(tmp_path) not in (without, with_reg)


def test_declared_agents_are_checked_in_features():
    X, metas, _ = small_dataset()
    prov = X[:, feature_names().index("agent_provenance_issues")]
    declared = np.array([bool(m.get("agent_id")) for m in metas])
    assert declared.any()
    assert not np.any(prov[declared] == -1)
    for i, m in enumerate(metas):
        if m["scenario"] in REGISTRY_SCENARIOS:
            assert prov[i] >= 1, m["scenario"]


def test_served_model_checks_provenance():
    model = small_model()
    assert model.registry is not None
    meta, events = next((m, e) for m, e in sessions() if m["scenario"] == "revoked_agent")
    _, details = model.score(events, details=True)
    assert "AGENT_REVOKED" in details["codes"]


def test_model_without_registry_attribute_still_scores():
    model = small_model()
    reg = model.registry
    try:
        del model.registry  # a model pickled before M5
        assert model.new_state(None).registry is None
    finally:
        model.registry = reg

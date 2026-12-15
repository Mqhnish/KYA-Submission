"""Team provenance and train/val invariance, using only temporary development sessions."""

import json

import numpy as np
import pytest

from demo.scripted_agent import demo_agent_id
from generator import dataset
from generator.real_agents.tasks import RUN_ACCOUNTS, agent_id_for
from generator.registry import (TEAM_AGENT_KEY_SEED, TEAM_OPERATOR, agent_signing_key, build_registry,
                                register_team_agents, unregistered_id)
from kya.mandate import public_key_b64
from kya.model import build_dataset
from kya.registry import AgentRegistry
from kya_fixtures import FIXTURE_SEEDS

SEED = FIXTURE_SEEDS[23]


def team_identities():
    return {**{agent_id_for(f"R{n:03d}"): "real_ollama_playwright" for n in range(1, 121)},
            **{demo_agent_id(case, account): "demo_scripted"
               for case in ("legit", "injected") for account in RUN_ACCOUNTS}}


def test_team_ids_match_harness_and_demo_with_clean_provenance():
    reg = AgentRegistry()
    register_team_agents(reg)
    expected = team_identities()
    assert len(expected) == 160
    assert set(reg.agents) == set(expected)
    assert reg.operators == {TEAM_OPERATOR}
    for agent_id, framework in expected.items():
        rec = reg.agents[agent_id]
        key = agent_signing_key(TEAM_AGENT_KEY_SEED, agent_id).verify_key
        assert rec.framework == framework
        assert rec.operator == TEAM_OPERATOR
        assert rec.public_key == public_key_b64(key)
        assert rec.good == rec.bad == 0
        assert not rec.revoked
        assert rec.reputation == 0.5
        assert reg.check_provenance(agent_id) == []
        assert reg.check_provenance(agent_id, key, TEAM_OPERATOR) == []
    assert reg.check_provenance(unregistered_id(SEED, 1)) == ["AGENT_UNKNOWN"]
    before = reg.to_dict()
    register_team_agents(reg)
    assert reg.to_dict() == before


@pytest.mark.parametrize("include_holdout", [False, True])
def test_both_registry_builds_add_team_without_changing_existing_records(include_holdout):
    # Context builds account/pool metadata only; no held-out sessions are generated or loaded.
    ctx = dataset.Context(SEED, include_holdout=include_holdout)
    before = build_registry(ctx.seed, ctx.pools)
    if ctx.test_ctx is not None:
        other = build_registry(ctx.test_ctx.seed, ctx.test_ctx.pools)
        before.operators |= other.operators
        before.agents.update(other.agents)
    after = dataset.build_registry_all(ctx)
    assert set(after.agents) - set(before.agents) == set(team_identities())
    assert after.operators == before.operators | {TEAM_OPERATOR}
    assert all(after.agents[a] == record for a, record in before.agents.items())


def test_team_registration_keeps_development_sessions_and_features_identical(tmp_path, monkeypatch):
    old, new = tmp_path / "before", tmp_path / "after"
    with monkeypatch.context() as patch:
        # Disabling only the new hook reconstructs the previous registry build.
        patch.setattr(dataset, "register_team_agents", lambda reg: None)
        dataset.write_dataset(old, seed=SEED, scale=0.03, development_only=True)
    dataset.write_dataset(new, seed=SEED, scale=0.03, development_only=True)

    split = json.loads((new / "split.json").read_text())
    assert split["mode"] == "development"
    assert split["sessions"]["train"] and split["sessions"]["val"]
    assert split["sessions"]["test"] == []
    assert (old / "split.json").read_bytes() == (new / "split.json").read_bytes()
    old_lines = (old / "sessions.jsonl").read_bytes().splitlines(keepends=True)
    new_lines = (new / "sessions.jsonl").read_bytes().splitlines(keepends=True)
    assert old_lines == new_lines
    assert {json.loads(line)["meta"]["session_id"] for line in new_lines} == (
        set(split["sessions"]["train"]) | set(split["sessions"]["val"]))

    old_rows, old_meta, old_splits = build_dataset(old)
    new_rows, new_meta, new_splits = build_dataset(new)
    assert old_meta == new_meta
    assert old_splits == new_splits
    np.testing.assert_array_equal(old_rows, new_rows)

    reg = AgentRegistry.load(str(new / "registry.json"))
    assert reg.check_provenance(agent_id_for("R082")) == []
    assert reg.check_provenance(demo_agent_id("legit", "ACC0101")) == []
    assert reg.check_provenance(unregistered_id(SEED, 1)) == ["AGENT_UNKNOWN"]

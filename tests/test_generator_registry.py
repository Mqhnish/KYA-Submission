"""Generator: the agent registry (data/registry.json) and its five scenarios (task A3, gap G8)."""

import json
from collections import Counter, defaultdict

import pytest

from generator.dataset import Context, build_history, build_registry_all, generate, write_dataset
from generator.keys import TEAM_PUBLIC_KEY_B64
from generator.registry import TEAM_OPERATOR, build_registry
from generator.scenarios import LEGIT_SCENARIOS, LOW_REP_OPERATOR, OPERATORS, REGISTRY_SCENARIOS
from kya.features import MandateLedger, SessionState
from kya.registry import AgentRegistry
from kya_fixtures import FIXTURE_SEED

SCALE = 0.25
EXPECTED = {"revoked_agent": ("AGENT_REVOKED",), "agent_key_mismatch": ("AGENT_KEY_MISMATCH",),
            "low_reputation_agent": ("AGENT_LOW_REPUTATION",), "legit_low_reputation_agent": ("AGENT_LOW_REPUTATION",),
            "legit_unregistered_agent": ("AGENT_UNKNOWN",)}


@pytest.fixture(scope="module")
def world():
    ctx = Context(FIXTURE_SEED)
    sessions = list(generate(FIXTURE_SEED, SCALE, validate=False, ctx=ctx))
    history = build_history(ctx)
    registry = build_registry_all(ctx)
    return ctx, sessions, history, registry


def _codes(s, history, registry):
    acc = s["meta"]["account_id"]
    st = SessionState(mandate_key=TEAM_PUBLIC_KEY_B64, registry=registry,
                      ledger=MandateLedger.from_records(history.get(acc, {}).get("mandates")))
    for e in s["events"]:
        st.update(e)
    return st


def test_registry_scenarios_give_their_code_and_nothing_else(world):
    _, sessions, history, registry = world
    seen = Counter()
    for s in sessions:
        sc = s["meta"]["scenario"]
        if sc not in REGISTRY_SCENARIOS:
            continue
        st = _codes(s, history, registry)
        assert tuple(sorted(st.agent_codes)) == EXPECTED[sc], (sc, st.agent_codes)
        assert not st.mandate_codes, (sc, st.mandate_codes)  # the mandate is valid and covers the payment
        assert s["meta"]["is_fraud"] == (sc not in LEGIT_SCENARIOS)
        seen[sc] += 1
    assert set(seen) == set(REGISTRY_SCENARIOS)


def test_existing_pool_agents_are_registered_and_clean(world):
    """Agents drawn from the framework pools are registered under approved operators with a good record, so the
    registry flags only made-up ids (AGENT_UNKNOWN) among the older scenarios."""
    _, sessions, history, registry = world
    by = defaultdict(Counter)
    for s in sessions:
        m = s["meta"]
        if m["scenario"] in REGISTRY_SCENARIOS or not m["agent_id"]:
            continue
        by[m["scenario"]][tuple(sorted(_codes(s, history, registry).agent_codes))] += 1
    for sc, c in by.items():
        assert set(c) <= {(), ("AGENT_UNKNOWN",)}, (sc, c)
    assert by["legit_in_mandate"] == Counter({(): sum(by["legit_in_mandate"].values())})
    assert ("AGENT_UNKNOWN",) in by["forged_mandate"]


def test_registry_codes_are_not_labels(world):
    """Unknown and low-reputation agents occur in legitimate and fraudulent sessions, so neither code is a label."""
    _, sessions, history, registry = world
    by = defaultdict(set)
    for s in sessions:
        if s["meta"]["agent_id"]:
            for c in _codes(s, history, registry).agent_codes:
                by[c].add(s["meta"]["is_fraud"])
    assert by["AGENT_UNKNOWN"] == {True, False}
    assert by["AGENT_LOW_REPUTATION"] == {True, False}


def test_reputation_comes_from_a_prior_record_not_from_sessions(world):
    ctx, _, _, registry = world
    assert registry.to_dict() == build_registry_all(ctx).to_dict()  # no session input at all
    assert build_registry(FIXTURE_SEED, ctx.pools).agents.keys() <= registry.agents.keys()
    assert set(registry.operators) == set(OPERATORS) | {LOW_REP_OPERATOR, TEAM_OPERATOR}
    for rec in registry.agents.values():
        if rec.operator == LOW_REP_OPERATOR:
            assert rec.outcomes >= registry.min_outcomes and rec.reputation < registry.low_reputation
        elif rec.operator == TEAM_OPERATOR:  # the team's own agents carry no outcome history
            assert rec.outcomes == 0 and rec.reputation == 0.5
        else:
            assert rec.reputation > 0.6


def test_write_dataset_writes_a_loadable_registry(tmp_path):
    write_dataset(tmp_path, FIXTURE_SEED, scale=0.05, validate=False, recorded_dir=tmp_path / "none")
    reg = AgentRegistry.load(str(tmp_path / "registry.json"))
    assert any(r.revoked for r in reg.agents.values()) and LOW_REP_OPERATOR in reg.operators
    assert json.loads((tmp_path / "registry.json").read_text(encoding="utf-8"))["agents"]

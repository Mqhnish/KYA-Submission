"""The agent registry the bank keeps (task A3, gap G8), written to data/registry.json by `make data`.

What the registry holds, in kya.registry.AgentRegistry's JSON form:
  operators  the approved operators: six ordinary ones and LOW_REP_OPERATOR, approved but with a poor record;
  agents     every agent id in the dataset's agent pools, plus the revoked and low-reputation pools below, each with
             its Ed25519 public key, operator, framework, revoked flag and outcome counts (good, bad).

Agents that are not in the registry: the fresh ids of attacks that make up an agent id (forged mandates, stolen
credentials) and the agents of `legit_unregistered_agent`. A provenance check on them gives AGENT_UNKNOWN.

The outcome counts are the bank's record from before the data window. They are drawn per agent from a fixed
distribution and never read any session's label, so reputation cannot leak a label into training or into test.

Agent keys are derived from public seed strings, like generator/keys.py: synthetic test keys, never real ones.
"""

from __future__ import annotations

import hashlib
import random

from nacl.signing import SigningKey

from kya.registry import AgentRegistry

from .real_agents.tasks import RUN_ACCOUNTS, agent_id_for
from .scenarios import LOW_REP_OPERATOR, OPERATORS, REGISTRY_DRIVERS, sha

N_SPECIAL = 5  # revoked and low-reputation agents per registry driver
TEAM_OPERATOR = "op_team_kya"
TEAM_AGENT_KEY_SEED = "team-agents-v1"  # public synthetic keys, independent of dataset seeds


def agent_signing_key(seed: int | str, name: str) -> SigningKey:
    """The Ed25519 key of a registered agent (or of an attacker's program, under another name)."""
    return SigningKey(hashlib.sha256(f"kya-agent-key/{seed}/{name}".encode("utf-8")).digest())


def register_team_agents(reg: AgentRegistry) -> None:
    """Register the bank's real-run and demo identities, without inventing outcome history.

    Both demo conditions are registered: provenance identifies the operator, while mandate checks
    still detect an injected payment. No sessions, labels or run outcomes are read here.
    """
    reg.add_operator(TEAM_OPERATOR)
    for run_no in range(1, 121):
        agent_id = agent_id_for(f"R{run_no:03d}")
        reg.register(agent_id, agent_signing_key(TEAM_AGENT_KEY_SEED, agent_id).verify_key,
                     TEAM_OPERATOR, "real_ollama_playwright")
    for case in ("legit", "injected"):
        for account_id in RUN_ACCOUNTS:
            # Same formula as demo.scripted_agent.demo_agent_id, without importing the demo client.
            agent_id = "agt_" + hashlib.sha256(f"kya-demo/{case}/{account_id}".encode()).hexdigest()[:12]
            reg.register(agent_id, agent_signing_key(TEAM_AGENT_KEY_SEED, agent_id).verify_key,
                         TEAM_OPERATOR, "demo_scripted")


def revoked_pool(seed: int, framework: str, n: int = N_SPECIAL) -> list[str]:
    return [f"agt_{sha(f'{seed}/revoked/{framework}/{k}')}" for k in range(n)]


def low_rep_pool(seed: int, framework: str, n: int = N_SPECIAL) -> list[str]:
    return [f"agt_{sha(f'{seed}/lowrep/{framework}/{k}')}" for k in range(n)]


def unregistered_id(seed: int, idx: int) -> str:
    return f"agt_{sha(f'{seed}/unregistered/{idx}')}"


def operator_of(seed: int, agent_id: str) -> str:
    return OPERATORS[int(sha(f"kya-operator/{seed}/{agent_id}", 8), 16) % len(OPERATORS)]


def _history(r: random.Random, low: bool) -> tuple[float, float]:
    """(good, bad) outcomes before the data window. Ordinary agents mostly behaved; low-reputation agents did not
    (reputation (1 + good) / (2 + good + bad) is at most 5/18 = 0.28, under the registry's 0.3 line)."""
    if low:
        return float(r.randint(1, 4)), float(r.randint(12, 25))
    return float(r.randint(5, 40)), float(r.choices((0, 1, 2), (0.6, 0.3, 0.1))[0])


def build_registry(seed: int, pools: dict[str, list[str]]) -> AgentRegistry:
    reg = AgentRegistry()
    for op in OPERATORS + (LOW_REP_OPERATOR,):
        reg.add_operator(op)

    def add(agent_id: str, framework: str, operator: str, low: bool = False, revoked: bool = False) -> None:
        rec = reg.register(agent_id, agent_signing_key(seed, agent_id).verify_key, operator, framework)
        rec.good, rec.bad = _history(random.Random(f"kya-reg/{seed}/{agent_id}"), low)
        rec.revoked = revoked

    for fw in sorted(pools):
        for a in pools[fw]:
            add(a, fw, operator_of(seed, a))
    for fw, _, _ in REGISTRY_DRIVERS:
        for a in revoked_pool(seed, fw):
            add(a, fw, operator_of(seed, a), revoked=True)
        for a in low_rep_pool(seed, fw):
            add(a, fw, LOW_REP_OPERATOR, low=True)
    return reg

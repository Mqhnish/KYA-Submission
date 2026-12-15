"""In-memory agent registry: who an agent is, who runs it, and how it has behaved.

Deterministic and offline. An agent is registered with its Ed25519 public key, its operator and its framework.
Provenance checks compare what a session presents (agent id, the agent key bound into its mandate, the operator)
with what was registered. Reputation is a Beta(1 + good, 1 + bad) posterior mean over reported outcomes, so a new
agent starts at 0.5 and moves with evidence.

Agents cannot prove possession of their key with the current event schema (there is no challenge-response), so
"key matches" means the key the mandate issuer bound into the mandate equals the registered key.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from kya.mandate import public_key_b64

REASON_TEXT: dict[str, str] = {
    "AGENT_UNDECLARED": "The session did not declare an agent identity.",
    "AGENT_UNKNOWN": "The agent is not in the agent registry.",
    "AGENT_REVOKED": "The agent's registration has been revoked.",
    "AGENT_OPERATOR_UNKNOWN": "The agent's operator is not a known, approved operator.",
    "AGENT_OPERATOR_MISMATCH": "The agent claims a different operator than the one it was registered with.",
    "AGENT_KEY_MISMATCH": "The agent's key does not match the key in the registry.",
    "AGENT_LOW_REPUTATION": "This agent has a poor track record of past outcomes.",
}

GOOD_OUTCOMES = frozenset({"legit", "legitimate", "good", "ok"})
BAD_OUTCOMES = frozenset({"fraud", "fraudulent", "bad", "malicious"})


def explain(code: str) -> str:
    return REASON_TEXT.get(code, code)


@dataclass
class AgentRecord:
    agent_id: str
    public_key: str  # base64url Ed25519 public key
    operator: str
    framework: str
    good: float = 0.0
    bad: float = 0.0
    revoked: bool = False

    @property
    def reputation(self) -> float:
        return (1.0 + self.good) / (2.0 + self.good + self.bad)

    @property
    def outcomes(self) -> float:
        return self.good + self.bad


@dataclass
class AgentRegistry:
    """Agents keyed by agent_id plus the set of approved operators."""

    operators: set[str] = field(default_factory=set)
    agents: dict[str, AgentRecord] = field(default_factory=dict)
    low_reputation: float = 0.3  # below this (with at least min_outcomes outcomes) -> AGENT_LOW_REPUTATION
    min_outcomes: int = 3

    # ----- registration -----
    def add_operator(self, operator: str) -> None:
        self.operators.add(operator)

    def register(self, agent_id: str, public_key: Any, operator: str, framework: str, *,
                 approve_operator: bool = False) -> AgentRecord:
        """Register (or re-key) an agent. `public_key` is a VerifyKey, SigningKey or base64url string.

        Re-registering keeps the agent's outcome history. The operator is not approved unless
        `approve_operator=True` or it was added with add_operator().
        """
        if not agent_id:
            raise ValueError("agent_id is required")
        key = public_key if isinstance(public_key, str) else public_key_b64(public_key)
        if approve_operator:
            self.operators.add(operator)
        old = self.agents.get(agent_id)
        rec = AgentRecord(agent_id, key, operator, framework)
        if old is not None:
            rec.good, rec.bad, rec.revoked = old.good, old.bad, old.revoked
        self.agents[agent_id] = rec
        return rec

    def revoke(self, agent_id: str) -> None:
        if agent_id in self.agents:
            self.agents[agent_id].revoked = True

    def get(self, agent_id: str | None) -> AgentRecord | None:
        return self.agents.get(agent_id) if agent_id else None

    def public_key(self, agent_id: str) -> str | None:
        rec = self.get(agent_id)
        return rec.public_key if rec else None

    # ----- reputation -----
    def record_outcome(self, agent_id: str, outcome: str | bool, weight: float = 1.0) -> float:
        """Record a labelled outcome ("legit"/"fraud", or True = legit) and return the new reputation.

        Unknown agents are ignored and get the prior 0.5 back.
        """
        rec = self.get(agent_id)
        if rec is None:
            return 0.5
        if weight < 0:
            raise ValueError("weight must be >= 0")
        good = outcome if isinstance(outcome, bool) else str(outcome).lower() in GOOD_OUTCOMES
        if not isinstance(outcome, bool) and str(outcome).lower() not in GOOD_OUTCOMES | BAD_OUTCOMES:
            raise ValueError(f"unknown outcome {outcome!r}")
        if good:
            rec.good += weight
        else:
            rec.bad += weight
        return rec.reputation

    def reputation(self, agent_id: str | None) -> float:
        """Reputation in [0, 1]; 0.5 for an unknown or undeclared agent (no evidence either way)."""
        rec = self.get(agent_id)
        return rec.reputation if rec else 0.5

    # ----- provenance -----
    def check_provenance(self, agent_id: str | None, presented_key: Any = None,
                         operator: str | None = None) -> list[str]:
        """Ordered reason codes; [] means the agent is registered, approved, not revoked and its key matches.

        `presented_key` is the agent key bound into its mandate (VerifyKey or base64url), if any; `operator` is the
        operator the agent claims, if any. Missing inputs skip the checks that need them.
        """
        if not agent_id:
            return ["AGENT_UNDECLARED"]
        rec = self.agents.get(agent_id)
        if rec is None:
            return ["AGENT_UNKNOWN"]
        codes = []
        if rec.revoked:
            codes.append("AGENT_REVOKED")
        if rec.operator not in self.operators:
            codes.append("AGENT_OPERATOR_UNKNOWN")
        if operator is not None and operator != rec.operator:
            codes.append("AGENT_OPERATOR_MISMATCH")
        if presented_key is not None:
            key = presented_key if isinstance(presented_key, str) else public_key_b64(presented_key)
            if key != rec.public_key:
                codes.append("AGENT_KEY_MISMATCH")
        if rec.outcomes >= self.min_outcomes and rec.reputation < self.low_reputation:
            codes.append("AGENT_LOW_REPUTATION")
        order = {c: i for i, c in enumerate(REASON_TEXT)}
        return sorted(set(codes), key=lambda c: order[c])

    # ----- persistence (plain JSON, for fixtures) -----
    def to_dict(self) -> dict:
        return {"operators": sorted(self.operators), "low_reputation": self.low_reputation,
                "min_outcomes": self.min_outcomes,
                "agents": [asdict(self.agents[k]) for k in sorted(self.agents)]}

    @classmethod
    def from_dict(cls, data: dict) -> "AgentRegistry":
        reg = cls(operators=set(data.get("operators", [])), low_reputation=data.get("low_reputation", 0.3),
                  min_outcomes=data.get("min_outcomes", 3))
        for a in data.get("agents", []):
            reg.agents[a["agent_id"]] = AgentRecord(**a)
        return reg

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1, sort_keys=True)

    @classmethod
    def load(cls, path: str) -> "AgentRegistry":
        with open(path, encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


__all__ = ["AgentRecord", "AgentRegistry", "REASON_TEXT", "explain"]

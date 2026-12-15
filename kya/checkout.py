"""Opt-in risk estimate for previously paid beneficiaries, fitted on training accounts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from kya import policy


@dataclass(frozen=True)
class TransferRisk:
    cap: int
    accounts: int
    upper_risk: float

    def estimate(self, amount, features, codes):
        if codes or not 0 < amount <= self.cap:
            return None
        f = features
        if (f["txn_count"] != 1 or f["new_payee_txns"] or f["distinct_payees"] != 1
                or f["agent_declared"] or f["mandate_present"] or f["novel_mcc_txns"]
                or f["amount_z_max"] >= policy.CADENCE_ONLY_AMOUNT_Z or f["distinct_user_agents"] > 1):
            return None
        for signal in policy.AUTOMATION_SIGNALS:
            if signal == "api_calls_without_page_view" and f["page_views"] == 0:
                continue
            if f[signal] > 0:
                return None
        return self.upper_risk


def fit_transfer_risk(rows, caps):
    """Rows contain only train prefixes. Count each account at most once per group and cap."""
    exposed = defaultdict(set)
    fraud = defaultdict(set)
    for meta, events in rows:
        if any(e.get("agent_id") or e.get("mandate") or e["type"] == "mandate_present" for e in events):
            continue
        txns = [e for e in events if e["type"] == "txn_initiate"]
        if len(txns) != 1:
            continue
        t = txns[0]
        if (t.get("source") != "server" or t.get("target") != "transfer" or not t.get("payee_id")
                or not isinstance(t.get("payee_new"), bool) or t["account_id"] != meta["account_id"]):
            continue
        for cap in caps:
            if 0 < t["amount_inr"] <= cap:
                key = cap, t["payee_new"]
                exposed[key].add(meta["account_id"])
                if meta["is_fraud"]:
                    fraud[key].add(meta["account_id"])
    profiles = {}
    for cap in caps:
        n = len(exposed[cap, False])
        if n >= 100 and not fraud[cap, False] and fraud[cap, True]:
            # Wilson upper endpoint with zero affected accounts. This is an account proxy,
            # not a guarantee about the next payment or a population prevalence estimate.
            profiles[cap] = TransferRisk(cap, n, 1.96**2 / (n + 1.96**2))
    return profiles

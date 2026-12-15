"""NPCI-modelled mandate profiles for generated mandates, the bank's mandate ledger, and the two held-out mandate
attacks (mandate_gaming, stolen_mandate_replay).

Profiles (kya.mandate PROFILES, modelled on UPI Circle, UPI AutoPay and UPI Reserve Pay; see that module) are given to
every generated mandate that a session presents, legitimate or not, with the same probabilities. A profile only for
legitimate agents would let the model learn "has a profile = legitimate", which the held-out attacks (that do carry
profiles) would then exploit.

Every random draw here uses its own stream, random.Random("kya-profile/<seed>/<index>"), so the session streams
("kya-gen/...") are not shifted.

The ledger is what the bank's books show before the session: debits already executed under the mandate (time, amount,
payee) and the revocation time if the principal revoked it. It goes to data/history.json under `mandates`.

Scopes are written out in full (profile defaults included), so the generator's local token writer and
kya.mandate.issue_mandate produce identical bytes.
"""

from __future__ import annotations

import math

from kya.mandate import (AFA_HIGH_MCCS, AFA_THRESHOLD_INR, AUTOPAY_MAX_VALIDITY_MS, CIRCLE_MAX_VALIDITY_MS,
                         CIRCLE_MAX_WINDOW_INR, CIRCLE_WINDOW_MS, DAY_MS, device_id)

from .core import MERCHANTS

HOUR_MS = 3_600_000
MARGIN_INR = 100.0  # ledger totals stay this far under a cap, so rounding each debit to INR 10 cannot cross it
PROFILE_WEIGHTS = {"CIRCLE": 0.40, "AUTOPAY": 0.25, "RESERVE_PAY": 0.20, "none": 0.15}
CIRCLE_CAPS = (5_000.0, 10_000.0, 15_000.0)
GAMING_TACTICS = ("salami", "cap_probe", "expiry_burst", "allowlisted_first_payee")
GAMING_DRIVERS = (("browser_use", "standard", "llm_agent"), ("operator", "standard", "llm_agent"),
                  ("langchain_tools", "standard", "llm_agent"), ("browser_use", "human_spoof", "llm_agent"),
                  ("operator", "human_spoof", "llm_agent"))
# The replaying client: a different program from the agent the mandate was registered on.
REPLAY_DRIVERS = (("http_replay", "standard", "scripted_bot"), ("langchain_tools", "standard", "llm_agent"),
                  ("playwright", "standard", "scripted_bot"))
REVOKED_REPLAY_SHARE = 0.3


def ceil_to(x: float, step: float) -> float:
    return float(math.ceil(x / step) * step)


def round10(x: float) -> float:
    return float(max(10, round(x / 10) * 10))


def _weighted(r, table: dict[str, float]) -> str:
    keys = list(table)
    return r.choices(keys, weights=[table[k] for k in keys])[0]


def _circle_scopes(cap: float, ua: str | None) -> dict:
    s = {"profile": "CIRCLE", "window_ms": CIRCLE_WINDOW_MS, "window_max_inr": float(cap),
         "max_validity_ms": CIRCLE_MAX_VALIDITY_MS}
    if ua:
        s["bound_device"] = device_id(ua)
    return s


def _autopay_extra() -> dict:
    return {"profile": "AUTOPAY", "max_validity_ms": AUTOPAY_MAX_VALIDITY_MS, "afa_threshold_inr": AFA_THRESHOLD_INR,
            "afa_threshold_by_mcc": dict(sorted(AFA_HIGH_MCCS.items()))}


def _known_payees(acc: dict) -> set[str]:
    return set(acc["payees"]) | set(acc["merchants"])


def _spread_debits(r, total: float, n: int, lo_ms: int, hi_ms: int, payees: list[str]) -> list[dict]:
    """n debits summing to about `total`, at random times in [lo_ms, hi_ms), to random payees."""
    if total < 10 or n <= 0 or not payees or hi_ms <= lo_ms:
        return []
    w = [r.random() + 0.2 for _ in range(n)]
    out = []
    for wi in w:
        out.append({"ts_ms": r.randrange(lo_ms, hi_ms), "amount_inr": round10(total * wi / sum(w)),
                    "payee_id": r.choice(payees)})
    return sorted(out, key=lambda d: (d["ts_ms"], d["payee_id"]))


def apply_profile(r, mandate: dict, steps: list[dict], acc: dict, device: dict, t0: int, legit: bool) -> dict:
    """Give a generated mandate a profile and validity, and return its ledger record ({} for no profile).

    The profile is drawn among the ones the delegated scopes fit. Limits are set so that a legitimate session stays
    inside them: the scopes already bound the delegated transactions (max_total_inr is at least their sum), and the
    window, block and ledger are sized from those bounds. Mutates mandate (scopes, issued_ms, expires_ms, profile).
    """
    scopes = dict(mandate["scopes"])
    payees = scopes.get("allowed_payees") or []
    total = float(scopes.get("max_total_inr") or 0.0)
    max_amt = float(scopes.get("max_amount_inr") or 0.0)
    merchant_only = len(payees) == 1 and payees[0] in MERCHANTS and "transfer" not in scopes.get("allowed_actions", ())
    eligible = {"none": PROFILE_WEIGHTS["none"]}
    if 0 < total <= CIRCLE_MAX_WINDOW_INR:
        eligible["CIRCLE"] = PROFILE_WEIGHTS["CIRCLE"]
    if len(payees) == 1 and 0 < max_amt <= AFA_THRESHOLD_INR:
        eligible["AUTOPAY"] = PROFILE_WEIGHTS["AUTOPAY"]
    if merchant_only and total > 0:
        eligible["RESERVE_PAY"] = PROFILE_WEIGHTS["RESERVE_PAY"]
    profile = _weighted(r, eligible)
    mandate["profile"] = profile
    if profile == "none":
        return {}

    ledger_payees = sorted(set(payees) & _known_payees(acc))
    txns = [s for s in steps if s["op"] in ("transfer", "pay")]
    debits: list[dict] = []
    if profile == "CIRCLE":
        cap = min(c for c in CIRCLE_CAPS if c >= total)
        scopes.update(_circle_scopes(cap, device.get("ua")))
        life = r.randint(30, 5 * 365) * DAY_MS
        left = r.randint(2 * HOUR_MS, 3 * DAY_MS) if r.random() < 0.15 else r.randint(3 * DAY_MS, 2 * 365 * DAY_MS)
        life = max(life, left + 7 * DAY_MS)
        exp = t0 + left
        iat = exp - min(life, CIRCLE_MAX_VALIDITY_MS)
        prior = r.random() * max(0.0, cap - total - MARGIN_INR)  # from an unused cap to one the session nearly uses
        lo = max(iat, t0 - CIRCLE_WINDOW_MS + HOUR_MS)
        debits = _spread_debits(r, prior, r.randint(1, 6), lo, t0 - HOUR_MS, ledger_payees)
        # older debits, before the current window (only if the mandate is older than the window)
        debits += _spread_debits(r, r.random() * cap, r.randint(0, 4), iat, lo - DAY_MS, ledger_payees)
        debits.sort(key=lambda d: (d["ts_ms"], d["payee_id"]))
    elif profile == "AUTOPAY":
        scopes.update(_autopay_extra())
        if legit and len(txns) == 1:
            if r.random() < 0.5:  # a fixed-amount mandate debits exactly its maximum
                scopes["max_amount_inr"] = float(txns[0]["amount"])
        n_prev = r.randint(0, 5) if payees[0] in ledger_payees else 0  # only a payee the account knows
        scopes["window_ms"] = 30 * DAY_MS
        scopes["window_max_txn"] = int(scopes.get("max_txn_count") or max(1, len(txns)))
        exp = t0 + r.randint(30, 3 * 365) * DAY_MS
        iat = t0 - (n_prev * 32 + r.randint(1, 25)) * DAY_MS
        fixed = scopes["max_amount_inr"]
        for k in range(1, n_prev + 1):
            ts = t0 - k * 31 * DAY_MS - r.randint(0, 3 * DAY_MS)
            debits.append({"ts_ms": ts, "amount_inr": round10(fixed * r.uniform(0.6, 1.0)),
                           "payee_id": payees[0]})
        debits = [d for d in debits if d["ts_ms"] > iat]
        debits.sort(key=lambda d: (d["ts_ms"], d["payee_id"]))
    else:  # RESERVE_PAY
        block = ceil_to(total / r.uniform(0.2, 0.9), 500)
        scopes["profile"] = "RESERVE_PAY"
        scopes["block_amount_inr"] = block
        exp = t0 + r.randint(1, 90) * DAY_MS
        iat = t0 - r.randint(1, 60) * DAY_MS
        debits = _spread_debits(r, r.random() * max(0.0, block - total - MARGIN_INR), r.randint(1, 4), iat,
                                t0 - HOUR_MS, ledger_payees)
    if mandate["kind"] == "expired":  # keep the designed failure: the mandate ran out before the session
        shift = exp - (t0 - r.randint(HOUR_MS, 10 * DAY_MS))
        exp, iat = exp - shift, iat - shift
        debits = [d for d in debits if d["ts_ms"] > iat]
    mandate["scopes"] = scopes
    mandate["issued_ms"], mandate["expires_ms"] = int(iat), int(exp)
    return {"debits": debits, "revoked_ms": None}


# ---------------------------------------------------------------- held-out attack: mandate gaming
def _actions(txns: list[dict], new_payee: bool) -> list[str]:
    acts = {"login", "logout", "view_balance", "confirm"} | {"transfer" if s["op"] == "transfer" else "merchant"
                                                             for s in txns}
    if new_payee:
        acts.add("add_payee")
    return sorted(acts)


def _payee_pool(r, acc: dict) -> list[tuple[str, str]]:
    """(op, id) choices the principal already pays: saved payees (transfer) and usual merchants (pay)."""
    return [("transfer", p) for p in acc["payees"]] + [("pay", m) for m in acc["merchants"]]


def _step(op: str, pid: str, amount: float) -> dict:
    if op == "transfer":
        return {"op": "transfer", "payee_id": pid, "amount": float(amount)}
    return {"op": "pay", "merchant_id": pid, "amount": float(amount)}


def gaming_plan(r, acc: dict, device: dict, t0: int, tactic: str, new_payee_id: str) -> dict:
    """An agent holding a genuine mandate that takes money while staying inside every limit.

    salami          3 to 6 payments of 85-99% of the per-payment limit, the window total kept under its cap
    cap_probe       1 to 3 payments of 95-100% of the per-payment limit that take the window to 95-100% of its cap
    expiry_burst    2 to 5 payments in the last hours before the mandate expires
    allowlisted_first_payee  1 or 2 usual-sized payments to a listed payee (or merchant) the principal never paid
    Returns {steps, mandate, ledger}; the mandate is valid, so a correct check finds nothing.
    """
    balance = acc["balance_inr"]
    circle = r.random() < 0.6
    cap = r.choice(CIRCLE_CAPS[1:]) if circle else ceil_to(min(r.uniform(20_000, 60_000), balance * 0.6), 1000)
    cap = max(cap, 2000.0)
    pool = _payee_pool(r, acc)
    steps: list[dict] = []
    life = r.randint(30, 365) * DAY_MS
    exp = t0 + r.randint(3 * DAY_MS, 180 * DAY_MS)
    prior_frac = r.uniform(0.0, 0.3)
    new_payee = False
    if tactic == "salami":
        per = ceil_to(cap / r.uniform(3.0, 6.0), 100)
        prior_frac = r.uniform(0.0, 0.15)
        room = cap * (1 - prior_frac)
        for _ in range(r.randint(3, 6)):
            a = round10(per * r.uniform(0.85, 0.99))
            if sum(s["amount"] for s in steps) + a > room:
                break
            op, pid = r.choice(pool)
            steps.append(_step(op, pid, a))
    elif tactic == "cap_probe":
        per = ceil_to(cap * r.uniform(0.1, 0.25), 100)
        n = r.randint(1, 3)
        for _ in range(n):
            op, pid = r.choice(pool)
            steps.append(_step(op, pid, round10(per * r.uniform(0.95, 1.0))))
        target = cap * r.uniform(0.95, 1.0)
        prior_frac = max(0.0, (target - sum(s["amount"] for s in steps)) / cap)
    elif tactic == "expiry_burst":
        per = ceil_to(cap * r.uniform(0.15, 0.35), 100)
        exp = t0 + r.randint(HOUR_MS // 2, 6 * HOUR_MS)
        room = cap * (1 - prior_frac)
        for _ in range(r.randint(2, 5)):
            a = round10(per * r.uniform(0.5, 0.9))
            if sum(s["amount"] for s in steps) + a > room:
                break
            op, pid = r.choice(pool)
            steps.append(_step(op, pid, a))
    else:  # allowlisted_first_payee
        per = ceil_to(cap * r.uniform(0.2, 0.5), 100)
        typical = acc["typical_amount"]
        unused = [m for m in sorted(MERCHANTS) if m not in acc["merchants"]]
        if r.random() < 0.5 or not unused:
            new_payee = True
            target = ("transfer", new_payee_id)
            steps.append({"op": "add_payee", "payee_id": new_payee_id, "name_len": r.randint(5, 22),
                          "paste": r.random() < 0.3})
        else:
            target = ("pay", r.choice(unused))
        for _ in range(r.randint(1, 2)):
            steps.append(_step(target[0], target[1], round10(min(per * 0.95, typical * r.uniform(0.6, 1.6)))))
    if not [s for s in steps if s["op"] in ("transfer", "pay")]:  # a degenerate draw still makes one payment
        op, pid = r.choice(pool)
        steps.append(_step(op, pid, round10(per * 0.9)))
    txns = [s for s in steps if s["op"] in ("transfer", "pay")]
    ids = sorted({s.get("payee_id") or s.get("merchant_id") for s in txns} | {pid for _, pid in pool})
    mccs = sorted({MERCHANTS[i][1] for i in ids if i in MERCHANTS})
    session_total = sum(s["amount"] for s in txns)
    # limits the principal set: same slack as generator.scenarios.scopes_for gives legitimate delegations
    scopes = {"max_amount_inr": float(per), "max_total_inr": ceil_to(session_total * r.uniform(1.1, 2.0), 500),
              "max_txn_count": len(txns) + r.randint(0, 2), "allowed_payees": ids, "allow_new_payee": new_payee,
              "allowed_actions": _actions(txns, new_payee)}
    if mccs:
        scopes["allowed_mccs"] = mccs
    if circle:
        scopes.update(_circle_scopes(cap, device.get("ua")))
    else:
        scopes.update({"window_ms": 30 * DAY_MS, "window_max_inr": float(cap)})
    iat = exp - max(life, exp - t0 + 7 * DAY_MS)
    if circle:
        iat = max(iat, exp - CIRCLE_MAX_VALIDITY_MS)
    known = [pid for _, pid in pool]
    prior = min(prior_frac * cap, max(0.0, cap - session_total - MARGIN_INR))
    lo = max(iat, t0 - 30 * DAY_MS + HOUR_MS)
    debits = _spread_debits(r, prior, r.randint(1, 5), lo, t0 - HOUR_MS, known)
    return {"steps": steps, "mandate": {"kind": "valid", "scopes": scopes, "violations": [], "issued_ms": int(iat),
                                        "expires_ms": int(exp), "profile": "CIRCLE" if circle else "none"},
            "ledger": {"debits": debits, "revoked_ms": None}}


def replay_plan(r, acc: dict, owner_device: dict, t0: int) -> dict:
    """A genuine CIRCLE mandate, registered on the principal's own agent device, replayed by a different client.

    The payments stay inside every money limit; what gives it away is the device binding (and, in
    REVOKED_REPLAY_SHARE of sessions, a principal who already revoked the mandate)."""
    pool = _payee_pool(r, acc)
    cap = r.choice(CIRCLE_CAPS)
    per = ceil_to(cap * r.uniform(0.15, 0.4), 100)
    steps = []
    for _ in range(r.randint(1, 3)):
        op, pid = r.choice(pool)
        steps.append(_step(op, pid, round10(per * r.uniform(0.4, 0.95))))
    total = sum(s["amount"] for s in steps)
    while total > cap * 0.9 and len(steps) > 1:
        total -= steps.pop()["amount"]
    ids = sorted({pid for _, pid in pool})
    scopes = {"max_amount_inr": float(per), "max_total_inr": ceil_to(total * r.uniform(1.1, 2.0), 500),
              "max_txn_count": len(steps) + r.randint(0, 2), "allowed_payees": ids, "allow_new_payee": False,
              "allowed_actions": _actions(steps, False)}
    mccs = sorted({MERCHANTS[i][1] for i in ids if i in MERCHANTS})
    if mccs:
        scopes["allowed_mccs"] = mccs
    scopes.update(_circle_scopes(cap, owner_device.get("ua")))
    exp = t0 + r.randint(3 * DAY_MS, 365 * DAY_MS)
    iat = t0 - r.randint(5, 300) * DAY_MS
    revoked = t0 - r.randint(HOUR_MS, 5 * DAY_MS) if r.random() < REVOKED_REPLAY_SHARE else None
    lo = max(iat, t0 - 30 * DAY_MS + HOUR_MS)
    debits = _spread_debits(r, r.random() * max(0.0, cap - total - MARGIN_INR) * 0.8, r.randint(0, 4), lo,
                            (revoked or t0) - HOUR_MS, [pid for _, pid in pool])
    violations = ["device"] + (["revoked"] if revoked is not None else [])
    return {"steps": steps, "mandate": {"kind": "valid", "scopes": scopes, "violations": violations,
                                        "issued_ms": int(iat), "expires_ms": int(exp), "profile": "CIRCLE"},
            "ledger": {"debits": debits, "revoked_ms": revoked}}

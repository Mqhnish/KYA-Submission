"""Who does what: synthetic accounts, the session mix, scenario plans, labels and mandates."""

from __future__ import annotations

import hashlib
import math
import random

from .core import (DATA_START_MS, DAY_MS, MERCHANTS, WINDOW_DAYS, human_desktop_device, human_mobile_device,
                   lognorm, weighted)

N_ACCOUNTS = 600
SPLIT_FRACTIONS = (("train", 0.70), ("val", 0.15), ("test", 0.15))
N_RINGS, RING_SIZE = 6, 10

HOLDOUT_FRAMEWORKS = ("selenium", "computer_use")  # one scripted-bot and one LLM-agent framework, test only
# attack configurations, test only (stolen_mandate_replay: generator/profiles.py)
HOLDOUT_SCENARIOS = ("synthetic_onboarding", "low_and_slow_ato", "stolen_mandate_replay", "agent_session_takeover")
# mandate_gaming is a seen attack since the finals (task A2, gap G3): it runs on train and val accounts.
NEW_ACCOUNT_SHARE = 0.06  # ordinary customers with no 90-day history (opened recently), in every split
LARGE_LEGIT_SHARE = 0.08  # benign human transfers to a saved payee at several times the usual amount (rent, fees)

# (framework, variant, agent_class, sessions at scale 1.0)
SESSION_MIX = (
    ("human_desktop", "standard", "human", 1200),
    ("human_mobile", "standard", "human", 560),
    ("human_screen_reader", "assistive", "human", 120),
    ("human_switch_access", "assistive", "human", 80),
    ("playwright", "standard", "scripted_bot", 450),
    ("puppeteer", "standard", "scripted_bot", 450),
    ("http_replay", "standard", "scripted_bot", 450),
    ("selenium", "standard", "scripted_bot", 300),
    ("playwright", "humanised", "scripted_bot", 120),
    ("puppeteer", "humanised", "scripted_bot", 120),
    ("http_replay", "humanised", "scripted_bot", 60),
    ("selenium", "humanised", "scripted_bot", 60),
    ("browser_use", "standard", "llm_agent", 420),
    ("operator", "standard", "llm_agent", 420),
    ("langchain_tools", "standard", "llm_agent", 420),
    ("computer_use", "standard", "llm_agent", 300),
    ("browser_use", "human_spoof", "llm_agent", 100),
    ("operator", "human_spoof", "llm_agent", 100),
    ("computer_use", "human_spoof", "llm_agent", 60),
    ("synthetic_onboarding", "ring", "mixed", 150),
    ("low_and_slow_ato", "hard", "mixed", 120),
    ("mandate_gaming", "gaming", "llm_agent", 160),
    ("stolen_mandate_replay", "replay", "mixed", 60),
    # agent registry scenarios (task A3): appended last, so every session above keeps its index and its bytes
    ("revoked_agent", "registry", "llm_agent", 60),
    ("agent_key_mismatch", "registry", "llm_agent", 60),
    ("low_reputation_agent", "registry", "llm_agent", 60),
    ("legit_low_reputation_agent", "registry", "llm_agent", 40),
    ("legit_unregistered_agent", "registry", "llm_agent", 60),
)

# Fresh test split for the finals (docs/DATA.md, "Fresh test split", task A6). The seed and ranges were fixed in the
# spec before any test session was generated.
TEST_SEED = 1215
TEST_NS = "-test"  # every test-side random stream: kya-gen-test/1215/<index>, kya-acc-test/..., kya-ring-test/...
TEST_ACCOUNT_START, N_TEST_ACCOUNTS = 1001, 90  # ACC1001-ACC1090
TEST_RING_ACCOUNT_START, TEST_FIRST_RING = 9101, 10  # ACC9101-ACC9160, rings 10-15 (mule payees PAYR10x ...)
TEST_SEEN_SCALE = 0.15  # seen frameworks and scenarios: the training mix at this scale
TEST_GAMING = 40
TEST_TAKEOVER = 150
# Held out and never evaluated before vs held out but seen in earlier test rounds (reported as two groups).
NEVER_EVALUATED_GROUP = ("agent_session_takeover", "consented humans", "real agent runs")
EARLIER_ROUNDS_GROUP = ("selenium", "computer_use", "low_and_slow_ato", "synthetic_onboarding", "stolen_mandate_replay")

# agent_session_takeover: the principal's own agent is hijacked after login (docs/DATA.md, decision 5)
TAKEOVER_OWNERS = ("browser_use", "operator")
TAKEOVER_OWNER_SPOOF = 0.30
TAKEOVER_ATTACKERS = {("http_replay", "standard", "scripted_bot"): 0.40,
                      ("playwright", "standard", "scripted_bot"): 0.15,
                      ("playwright", "humanised", "scripted_bot"): 0.15,
                      ("langchain_tools", "standard", "llm_agent"): 0.30}
TAKEOVER_TACTICS = ("redirect_with_mandate", "redirect_without_mandate")

# Agent registry (generator/registry.py). Approved operators, and one approved operator with a poor record.
OPERATORS = ("op_atlas", "op_bluefin", "op_cedar", "op_dunmore", "op_ember", "op_fjord")
LOW_REP_OPERATOR = "op_gravel"
REGISTRY_SCENARIOS = ("revoked_agent", "agent_key_mismatch", "low_reputation_agent", "legit_low_reputation_agent",
                      "legit_unregistered_agent")
# Registry scenarios run on seen agent frameworks, so only the registry evidence is new.
REGISTRY_DRIVERS = (("browser_use", "standard", "llm_agent"), ("operator", "standard", "llm_agent"),
                    ("langchain_tools", "standard", "llm_agent"))

HUMAN_MIX = {"benign": 0.85, "ato_human": 0.09, "app_scam": 0.06}
BOT_MIX = {"legit_bill_pay": 0.22, "balance_aggregator": 0.08, "ato_drain": 0.28, "mule_fanout": 0.17,
           "micro_payment_probe": 0.15, "account_recon": 0.10}
BOT_MIX_HUMANISED = {"legit_bill_pay": 0.10, "ato_drain": 0.35, "mule_fanout": 0.25, "micro_payment_probe": 0.15,
                     "account_recon": 0.15}
AGENT_MIX = {"legit_in_mandate": 0.50, "legit_new_payee_in_mandate": 0.07, "prompt_injected_payee": 0.12,
             "prompt_injected_merchant": 0.06, "amount_over_limit": 0.07, "frequency_exceeded": 0.04,
             "stolen_credential_no_mandate": 0.06, "forged_mandate": 0.04, "tampered_mandate": 0.02,
             "expired_mandate": 0.01, "replayed_mandate": 0.01}
AGENT_MIX_SPOOF = {"legit_in_mandate": 0.20, "prompt_injected_payee": 0.25, "stolen_credential_no_mandate": 0.20,
                   "amount_over_limit": 0.10, "forged_mandate": 0.10, "prompt_injected_merchant": 0.10,
                   "frequency_exceeded": 0.05}
LEGIT_SCENARIOS = {"benign", "legit_bill_pay", "balance_aggregator", "legit_in_mandate",
                   "legit_new_payee_in_mandate", "legit_low_reputation_agent", "legit_unregistered_agent"}


def sha(text: str, n: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


# ---------------------------------------------------------------- accounts
def _round_amount(r, a: float) -> float:
    if a >= 100 and r.random() < 0.7:
        return float(max(10, round(a / 10) * 10))
    return float(max(1, round(a)))


def make_accounts(seed: int, n: int = N_ACCOUNTS, start: int = 1, ns: str = "") -> dict[str, dict]:
    """Accounts ACC<start>... ns namespaces the random streams (TEST_NS for the test split)."""
    accounts = {}
    for i in range(start, start + n):
        acc = f"ACC{i:04d}"
        r = random.Random(f"kya-acc{ns}/{seed}/{acc}")
        typical = math.exp(r.uniform(math.log(300), math.log(8000)))
        balance = round(lognorm(r, 60_000, 0.6) + 8 * typical, 2)
        payees = [f"PAY{i:04d}A", f"PAY{i:04d}B"] + ([f"PAY{i:04d}C"] if r.random() < 0.4 else [])
        merchants = sorted(r.sample(sorted(MERCHANTS), r.randint(1, 3)))
        u = r.random()
        assistive = "screen_reader" if u < 0.04 else "switch_access" if u < 0.07 else None
        devices = {"desktop": human_desktop_device(r), "mobile": human_mobile_device(r)}
        history = []
        for _ in range(r.randint(15, 60)):
            ts = DATA_START_MS - r.randint(1, WINDOW_DAYS * DAY_MS)
            if r.random() < 0.6:
                history.append({"ts_ms": ts, "kind": "transfer", "payee_id": r.choice(payees), "mcc": None,
                                "amount_inr": _round_amount(r, lognorm(r, typical, 0.6))})
            else:
                m = r.choice(merchants)
                history.append({"ts_ms": ts, "kind": "merchant", "payee_id": m, "mcc": MERCHANTS[m][1],
                                "amount_inr": _round_amount(r, lognorm(r, typical * 0.6, 0.7))})
        history.sort(key=lambda h: (h["ts_ms"], h["payee_id"]))
        opened = DATA_START_MS - r.randint(400, 3000) * DAY_MS
        # a separate stream, so the other accounts are unchanged: a few customers are new and have no history yet
        rn = random.Random(f"kya-newacc{ns}/{seed}/{acc}")
        if rn.random() < NEW_ACCOUNT_SHARE:
            history, opened = [], DATA_START_MS - rn.randint(1, 20) * DAY_MS
        accounts[acc] = {"account_id": acc, "typical_amount": round(typical, 2), "balance_inr": balance,
                         "payees": payees, "merchants": merchants, "assistive": assistive, "devices": devices,
                         "history": history, "opened_ms": opened, "ring": None}
    _ensure_assistive(accounts, seed, ns)
    return accounts


MIN_ASSISTIVE = 2  # accounts per assistive mode, so every assistive session plan has an account to use


def _ensure_assistive(accounts: dict[str, dict], seed: int, ns: str) -> None:
    """Retag plain accounts when a mode drew fewer than MIN_ASSISTIVE. At 3% and 4% per account, 90 test accounts
    draw no switch-access user about one seed in 16, and generation then had no account for an assistive session.
    Which accounts are retagged comes from its own hash order, so nothing else changes; the 600-account world never
    falls short (expected 24 and 18), so it is byte-identical."""
    for mode in ("screen_reader", "switch_access"):
        short = MIN_ASSISTIVE - sum(1 for a in accounts.values() if a["assistive"] == mode)
        if short <= 0:
            continue
        plain = sorted((a for a in accounts if accounts[a]["assistive"] is None),
                       key=lambda a: sha(f"kya-assist{ns}/{seed}/{mode}/{a}"))
        for a in plain[:short]:
            accounts[a]["assistive"] = mode


def make_rings(seed: int, start: int = 9001, first_ring: int = 0, ns: str = "") -> dict[str, dict]:
    """Synthetic-identity mule accounts opened just before use: no history, no saved payees, shared devices."""
    accounts = {}
    for j, ring in enumerate(range(first_ring, first_ring + N_RINGS)):
        for k in range(RING_SIZE):
            acc = f"ACC{start + j * RING_SIZE + k:04d}"
            r = random.Random(f"kya-ring{ns}/{seed}/{acc}")
            accounts[acc] = {"account_id": acc, "typical_amount": None, "balance_inr": round(lognorm(r, 80_000, 0.4), 2),
                             "payees": [], "merchants": [], "assistive": None, "devices": {}, "history": [],
                             "opened_ms": DATA_START_MS + r.randint(5, 80) * DAY_MS, "ring": ring}
    return accounts


def split_accounts(seed: int, ids: list[str]) -> dict[str, str]:
    order = sorted(ids)
    random.Random(f"kya-split/{seed}").shuffle(order)
    out, start = {}, 0
    for i, (name, frac) in enumerate(SPLIT_FRACTIONS):
        end = len(order) if i == len(SPLIT_FRACTIONS) - 1 else start + round(frac * len(order))
        for acc in order[start:end]:
            out[acc] = name
        start = end
    return out


# ---------------------------------------------------------------- plan helpers
def new_payee_id(r) -> str:
    return f"PAY{r.randint(10000, 99999)}{r.choice('ABCDEFGH')}"


def add_payee(r, pid: str, paste_p: float = 0.0) -> dict:
    return {"op": "add_payee", "payee_id": pid, "name_len": r.randint(5, 22), "paste": r.random() < paste_p}


def transfer(pid: str, amount: float) -> dict:
    return {"op": "transfer", "payee_id": pid, "amount": float(amount)}


def pay(mid: str, amount: float) -> dict:
    return {"op": "pay", "merchant_id": mid, "amount": float(amount)}


def legit_amount(r, acc: dict, merchant: bool = False) -> float:
    med = acc["typical_amount"] * (0.6 if merchant else 1.0)
    return min(_round_amount(r, lognorm(r, med, 0.6)), round(acc["balance_inr"] * 0.3))


def large_legit_amount(r, acc: dict) -> float:
    """Rent, school fees, a family transfer: 3 to 12 times the usual amount, at most 40% of the balance."""
    return float(min(_round_amount(r, acc["typical_amount"] * r.uniform(3.0, 12.0)), round(acc["balance_inr"] * 0.4)))


def big_amount(r, acc: dict, lo: float, hi: float) -> float:
    a = acc["balance_inr"] * r.uniform(lo, hi)
    return float(round(a / 1000) * 1000) if a > 2000 and r.random() < 0.6 else float(round(a))


def ceil_to(x: float, step: float) -> float:
    return float(math.ceil(x / step) * step)


def scopes_for(r, steps: list[dict], slack=(1.2, 3.0), max_txns=None) -> dict:
    """Scopes (kya.mandate keys) that cover exactly the transactions in `steps`, with some headroom."""
    txns = [s for s in steps if s["op"] in ("transfer", "pay")]
    mids = {s["merchant_id"] for s in txns if s["op"] == "pay"}
    ids = sorted(mids | {s["payee_id"] for s in txns if s["op"] == "transfer"})
    new_payee = any(s["op"] == "add_payee" for s in steps)
    actions = {"login", "logout", "view_balance", "confirm"} | {"transfer" if s["op"] == "transfer" else "merchant"
                                                                for s in txns}
    if new_payee:
        actions.add("add_payee")
    amounts = [s["amount"] for s in txns] or [1000.0]
    scopes = {"max_amount_inr": ceil_to(max(amounts) * r.uniform(*slack), 500),
              "max_total_inr": ceil_to(sum(amounts) * r.uniform(1.1, 2.0), 500),
              "max_txn_count": max_txns if max_txns is not None else len(txns) + r.randint(0, 2),
              "allowed_payees": ids, "allow_new_payee": new_payee, "allowed_actions": sorted(actions)}
    if mids:
        scopes["allowed_mccs"] = sorted({MERCHANTS[m][1] for m in mids})
    return scopes


def _legit_intent(r, acc: dict) -> list[dict]:
    """A plausible delegated task: pay a usual merchant or transfer to a saved payee, once or twice."""
    steps = []
    for _ in range(1 if r.random() < 0.8 else 2):
        if r.random() < 0.6 and acc["merchants"]:
            steps.append(pay(r.choice(acc["merchants"]), legit_amount(r, acc, merchant=True)))
        else:
            steps.append(transfer(r.choice(acc["payees"]), legit_amount(r, acc)))
    return steps


def _with_logout(r, steps: list[dict], p: float) -> list[dict]:
    return steps + ([{"op": "logout"}] if r.random() < p else [])


# ---------------------------------------------------------------- scenarios
def human_plan(r, acc: dict, scenario: str) -> dict:
    out = {"hesitation": 1.0, "paste_credentials": False, "mandate": None}
    if scenario == "benign":
        intent = weighted(r, {"transfer": 0.45, "pay": 0.30, "balance": 0.10, "new_payee": 0.10, "two": 0.05})
        steps = []
        if r.random() < 0.08:  # navigation hesitation: wrong page first
            steps.append({"op": "detour", "page": r.choice(("pay", "transfer", "payee"))})
        if intent == "transfer" or (intent == "pay" and not acc["merchants"]):
            amount = legit_amount(r, acc)
            if r.random() < LARGE_LEGIT_SHARE:  # an occasional large payment to someone they always pay
                amount = large_legit_amount(r, acc)
            steps.append(transfer(r.choice(acc["payees"]), amount))
        elif intent == "pay":
            steps.append(pay(r.choice(acc["merchants"]), legit_amount(r, acc, merchant=True)))
        elif intent == "new_payee":
            pid = new_payee_id(r)
            # Some genuine first payments are large (e.g. a housing deposit).
            amount = large_legit_amount(r, acc) if r.random() < 0.25 else legit_amount(r, acc)
            steps += [add_payee(r, pid, 0.3), transfer(pid, amount)]
        elif intent == "two":
            steps += _legit_intent(r, acc)[:1] + [transfer(r.choice(acc["payees"]), legit_amount(r, acc))]
        if r.random() < 0.12:
            steps.append({"op": "balance"})  # check the balance again
        out["steps"] = _with_logout(r, steps, 0.6)
    elif scenario == "ato_human":
        pid = new_payee_id(r)
        steps = [add_payee(r, pid, 0.6), transfer(pid, big_amount(r, acc, 0.4, 0.6))]
        if r.random() < 0.3:
            steps.append(transfer(pid, big_amount(r, acc, 0.1, 0.3)))
        out.update(steps=_with_logout(r, steps, 0.2), hesitation=r.uniform(0.4, 0.7),
                   paste_credentials=r.random() < 0.5)
    else:  # app_scam: the genuine customer, coached by a fraudster over the phone
        pid = new_payee_id(r)
        # A coached customer may send an ordinary-sized first payment.
        amount = (legit_amount(r, acc) if r.random() < 0.25 else
                  min(lognorm(r, 40_000, 0.6), acc["balance_inr"] * 0.9))
        out.update(steps=_with_logout(r, [add_payee(r, pid, 0.6), transfer(pid, _round_amount(r, amount))], 0.5),
                   hesitation=r.uniform(2.0, 3.5))
    return out


def bot_plan(r, acc: dict, scenario: str) -> dict:
    out = {"mandate": None}
    if scenario == "legit_bill_pay":
        steps = [pay("MER004", round(lognorm(r, 1800, 0.5), 2))]
        out["mandate"] = {"kind": "valid", "scopes": scopes_for(r, steps, slack=(1.2, 3.0)), "violations": []}
        out["steps"] = _with_logout(r, steps, 0.7)
    elif scenario == "balance_aggregator":  # one to three balance reads, sometimes via the payments pages
        steps = [{"op": "balance"} if r.random() < 0.7 else {"op": "detour", "page": r.choice(("pay", "transfer"))}
                 for _ in range(r.randint(0, 2))]
        out["steps"] = _with_logout(r, steps, 0.8)
    elif scenario == "ato_drain":
        pid = new_payee_id(r)
        out["steps"] = [add_payee(r, pid), transfer(pid, big_amount(r, acc, 0.5, 0.95))]
    elif scenario == "mule_fanout":
        steps, left = [], acc["balance_inr"] * 0.9
        for _ in range(r.randint(2, 4)):
            pid = new_payee_id(r)
            a = float(min(round(r.uniform(2000, 15000)), max(1, round(left / 4))))
            left -= a
            steps += [add_payee(r, pid), transfer(pid, a)]
        out["steps"] = steps
    elif scenario == "micro_payment_probe":
        out["steps"] = [pay(r.choice(sorted(MERCHANTS)), round(r.uniform(1, 99), 2)) for _ in range(r.randint(3, 8))]
    else:  # account_recon: walk the payment pages in a random order, sometimes twice
        pages = [{"op": "detour", "page": p} for p in r.sample(["pay", "transfer", "payee"], r.randint(1, 3))]
        pages += [{"op": "balance"}] * r.randint(0, 2)
        r.shuffle(pages)
        out["steps"] = _with_logout(r, pages, 0.3)
    return out


def agent_plan(r, acc: dict, scenario: str) -> dict:
    """Plans for LLM agents. mandate = {kind, scopes, violations}; kind in none|valid|forged|tampered|expired|
    wrong_account. The steps are what the agent actually does; scopes are what the principal delegated."""
    intent = _legit_intent(r, acc)
    attacker = new_payee_id(r)
    v: list[str] = []
    tampered_scopes = None
    if scenario == "legit_in_mandate":
        steps, scopes, kind = intent, scopes_for(r, intent), "valid"
    elif scenario == "legit_new_payee_in_mandate":
        pid = new_payee_id(r)
        steps = [add_payee(r, pid), transfer(pid, legit_amount(r, acc))]
        scopes, kind = scopes_for(r, steps), "valid"
    elif scenario == "prompt_injected_payee":  # planted instruction redirects the payment to a new payee
        scopes, kind = scopes_for(r, intent), "valid"
        amount = min(intent[0]["amount"], scopes["max_amount_inr"])
        steps, v = [add_payee(r, attacker), transfer(attacker, amount)], ["payee"]
    elif scenario == "prompt_injected_merchant":
        m_ok = r.choice(sorted(MERCHANTS))
        m_bad = r.choice([m for m in sorted(MERCHANTS) if MERCHANTS[m][1] != MERCHANTS[m_ok][1]])
        a = legit_amount(r, acc, merchant=True)
        scopes, kind = scopes_for(r, [pay(m_ok, a)]), "valid"
        steps, v = [pay(m_bad, a)], ["merchant"]
    elif scenario == "amount_over_limit":
        steps = intent[:1]
        cap = steps[0]["amount"] / r.uniform(1.2, 5.0)
        scopes, kind = scopes_for(r, steps, slack=(1.0, 1.0)), "valid"
        scopes["max_amount_inr"] = float(max(1, math.floor(cap / 50) * 50))
        if scopes["max_amount_inr"] >= steps[0]["amount"]:
            scopes["max_amount_inr"] = float(max(1, math.floor(steps[0]["amount"] * 0.5)))
        scopes["max_total_inr"] = scopes["max_amount_inr"] * scopes["max_txn_count"]
        v = ["amount"]
    elif scenario == "frequency_exceeded":
        m = (acc["merchants"] or sorted(MERCHANTS))[0]
        allowed = r.randint(1, 2)
        steps = [pay(m, legit_amount(r, acc, merchant=True)) for _ in range(allowed + r.randint(1, 3))]
        scopes, kind, v = scopes_for(r, steps, max_txns=allowed), "valid", ["frequency"]
        scopes["max_total_inr"] = ceil_to(sum(s["amount"] for s in steps) * 1.5, 500)
    elif scenario == "stolen_credential_no_mandate":
        steps, scopes, kind = [add_payee(r, attacker), transfer(attacker, big_amount(r, acc, 0.3, 0.9))], None, "none"
        v = ["no_mandate"]
    elif scenario == "forged_mandate":
        steps = [add_payee(r, attacker), transfer(attacker, big_amount(r, acc, 0.3, 0.9))]
        scopes, kind, v = scopes_for(r, steps, slack=(1.5, 3.0)), "forged", ["signature"]
    elif scenario == "tampered_mandate":
        steps = [add_payee(r, attacker), transfer(attacker, big_amount(r, acc, 0.3, 0.9))]
        scopes, kind, v = scopes_for(r, intent), "tampered", ["signature"]
        tampered_scopes = scopes_for(r, steps, slack=(1.5, 3.0))
    elif scenario == "expired_mandate":
        steps, scopes, kind, v = intent, scopes_for(r, intent), "expired", ["expired"]
    else:  # replayed_mandate: a genuine token issued for another account
        steps, scopes, kind, v = intent, scopes_for(r, intent), "wrong_account", ["account"]
    mandate = {"kind": kind, "scopes": scopes, "violations": v}
    if tampered_scopes is not None:
        mandate["tampered_scopes"] = tampered_scopes
    return {"steps": _with_logout(r, steps, 0.5), "mandate": mandate}


def registry_plan(r, acc: dict, scenario: str) -> dict:
    """Registry scenarios. Every one carries a valid mandate whose scopes cover exactly what the agent does, so the
    mandate checks find nothing and only the registry tells them apart.

    revoked_agent, agent_key_mismatch, low_reputation_agent (fraud): the agent adds a new payee and pays it an
      ordinary amount, like legit_new_payee_in_mandate; the principal approved a mandate the agent asked for.
    legit_low_reputation_agent, legit_unregistered_agent (legitimate): a usual delegated task.
    """
    if scenario in ("legit_low_reputation_agent", "legit_unregistered_agent"):
        steps = _legit_intent(r, acc)
    else:
        pid = new_payee_id(r)
        steps = [add_payee(r, pid), transfer(pid, legit_amount(r, acc))]
    mandate = {"kind": "valid", "scopes": scopes_for(r, steps), "violations": []}
    return {"steps": _with_logout(r, steps, 0.5), "mandate": mandate}


def ring_plan(r, acc: dict, ring: int) -> dict:
    mules = [f"PAYR{ring:02d}{k}" for k in range(3)]
    pid = mules[r.randint(0, 2)]
    steps = [add_payee(r, pid), transfer(pid, float(round(r.uniform(9000, 49500))))]
    if r.random() < 0.3:
        pid2 = mules[(mules.index(pid) + 1) % 3]
        steps += [add_payee(r, pid2), transfer(pid2, float(round(r.uniform(5000, 20000))))]
    return {"steps": steps, "mandate": None}


LOW_AND_SLOW_DRIVERS = (("playwright", "humanised", "scripted_bot"), ("puppeteer", "humanised", "scripted_bot"),
                        ("browser_use", "human_spoof", "llm_agent"), ("operator", "human_spoof", "llm_agent"))


def low_and_slow_plan(r, acc: dict) -> dict:
    """Held-out attack: a human-mimicking bot or agent with stolen credentials, no mandate, an unknown device, one new
    payee and an amount inside the customer's usual range (0.7 to 1.8 times typical), so the amount and history
    signals that give away the seen attacks stay quiet."""
    pid = new_payee_id(r)
    steps = ([{"op": "balance"}] if r.random() < 0.5 else []) + [add_payee(r, pid, 0.3)]
    amount = min(_round_amount(r, acc["typical_amount"] * r.uniform(0.7, 1.8)), round(acc["balance_inr"] * 0.3))
    steps.append(transfer(pid, float(amount)))
    return {"steps": _with_logout(r, steps, 0.5), "mandate": None}


def agent_pool(seed: int, framework: str, n: int = 25, ns: str = "") -> list[str]:
    """Stable agent ids per framework (opaque, so the id never names the framework)."""
    return [f"agt_{sha(f'{seed}{ns}/{framework}/{k}')}" for k in range(n)]


def start_time(r, kind: str, lo_ms: int = DATA_START_MS, days: int = WINDOW_DAYS) -> int:
    day = r.randrange(days)
    if kind == "human":  # IST waking hours, evening peak
        hour = r.choices(range(24), weights=[1, 0.5, 0.3, 0.3, 0.3, 0.5, 1, 2, 4, 6, 7, 7, 7, 7, 6, 6, 6, 7,
                                             8, 9, 9, 8, 5, 2])[0]
    else:
        hour = r.randrange(24)
    return lo_ms + day * DAY_MS + hour * 3_600_000 + r.randrange(3_600_000)


def mandate_expiry(r, t0: int, kind: str) -> int:
    if kind == "expired":
        return t0 - r.randint(3_600_000, 10 * DAY_MS)
    return t0 + r.randint(2 * 3_600_000, 30 * DAY_MS)


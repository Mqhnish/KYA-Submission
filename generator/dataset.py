"""Generate the labelled dataset and the split manifest.

Outputs (all byte-identical for the same seed and scale):
  data/sessions.jsonl  one JSON object per session: {"meta": {...labels...}, "events": [...kya.schema events...]}
  data/split.json      train/val/test by account AND framework, with the held-out frameworks and attack config
  data/history.json    the principal's synthetic 90-day history per account (transactions, known devices, payees)

Consented recordings, once ingested (`python -m generator.humans.ingest`, into data/recorded/), are appended after
the generated sessions, each in the split persisted for its participant (generator/humans/assignments.json), and given
the history of the simulated account with the same number. Collected real agent runs (data/real_agents/) all go to
test on their principal's mock-bank account, one of ACC0101-ACC0120, which hold no simulated session.
Before writing, the assembled split is checked (generator/leakage.py); a leak stops the build.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Iterable

from kya.mandate import device_id, public_key_b64

from .agents import Agent, agent_device
from .bots import Bot, bot_device
from .core import DAY_MS, SessionBuilder, clamp, human_desktop_device, human_mobile_device, lognorm, weighted
from .flows import run
from .humans.model import Human
from .keys import TEAM_PUBLIC_KEY_B64, TEAM_PUBLIC_KEY_HEX, forger_signing_key, team_signing_key
from .mandates import pick_issuer, tamper
from .leakage import check_split
from .profiles import GAMING_DRIVERS, GAMING_TACTICS, REPLAY_DRIVERS, apply_profile, gaming_plan, replay_plan
from .real_agents.tasks import RUN_ACCOUNTS
from .registry import (agent_signing_key, build_registry, low_rep_pool, register_team_agents, revoked_pool,
                       unregistered_id)
from .scenarios import (AGENT_MIX, AGENT_MIX_SPOOF, BOT_MIX, BOT_MIX_HUMANISED, EARLIER_ROUNDS_GROUP,
                        HOLDOUT_FRAMEWORKS, HOLDOUT_SCENARIOS, HUMAN_MIX, LEGIT_SCENARIOS, LOW_AND_SLOW_DRIVERS,
                        N_TEST_ACCOUNTS, NEVER_EVALUATED_GROUP, REGISTRY_DRIVERS, REGISTRY_SCENARIOS, SESSION_MIX,
                        TAKEOVER_ATTACKERS, TAKEOVER_OWNER_SPOOF, TAKEOVER_OWNERS, TAKEOVER_TACTICS,
                        TEST_ACCOUNT_START, TEST_FIRST_RING, TEST_GAMING, TEST_NS, TEST_RING_ACCOUNT_START,
                        TEST_SEED, TEST_SEEN_SCALE, TEST_TAKEOVER, add_payee, agent_plan, agent_pool, big_amount,
                        bot_plan, human_plan, low_and_slow_plan, make_accounts, make_rings, mandate_expiry,
                        new_payee_id, registry_plan, ring_plan, sha, split_accounts, start_time, transfer)

GENERATOR_VERSION = "1.0"
DEFAULT_SEED = 2026
RING_DRIVERS = ("playwright", "http_replay", "langchain_tools")
POOL_AGENT_SCENARIOS = {"legit_in_mandate", "legit_new_payee_in_mandate", "prompt_injected_payee",
                        "prompt_injected_merchant", "amount_over_limit", "frequency_exceeded", "tampered_mandate",
                        "expired_mandate", "replayed_mandate"}


def holdout_seed_for(seed: int) -> int:
    """The test world's seed for a train/val seed: TEST_SEED for the production seed, seed + 1 for any other (test
    fixtures), so a fixture build never draws from the finals held-out streams."""
    return TEST_SEED if seed == DEFAULT_SEED else seed + 1


class Context:
    """Accounts, keys and agent pools for one part of the dataset.

    Context(seed) is the train/val world (seed 2026). Its own test accounts and rings were the earlier test split;
    they are retired (docs/DATA.md, "Fresh test split", decision 2) and listed in `retired`. The new test split is a
    second context, Context(TEST_SEED, test=True), with its own accounts ACC1001-ACC1090, rings ACC9101-ACC9160,
    agent pools and random streams; the train/val context holds it as `test_ctx`.

    The mock-bank accounts kept for real agent runs (RUN_ACCOUNTS, ACC0101-ACC0120) are `reserved`: no simulated
    session uses them, so a real run in test never shares an account with a train or val session.
    """

    def __init__(self, seed: int, test: bool = False, test_seed: int | None = None, *, include_holdout: bool = True):
        self.seed = seed
        self.is_test = test
        self.ns = TEST_NS if test else ""  # namespaces the session streams: kya-gen-test/1215/<index>
        if test:
            self.accounts = make_accounts(seed, N_TEST_ACCOUNTS, TEST_ACCOUNT_START, TEST_NS)
            self.rings = make_rings(seed, TEST_RING_ACCOUNT_START, TEST_FIRST_RING, TEST_NS)
            self.split_of = {a: "test" for a in self.accounts}
        else:
            self.accounts = make_accounts(seed)
            self.rings = make_rings(seed)
            self.split_of = split_accounts(seed, sorted(self.accounts))
        for acc in self.rings:  # synthetic-onboarding accounts exist only in the test split
            self.split_of[acc] = "test"
        ids = sorted(self.accounts)
        self.all_ids = ids
        self.test_ids = [a for a in ids if self.split_of[a] == "test"]
        self.plain_ids = [a for a in ids if self.accounts[a]["assistive"] is None]
        self.plain_test_ids = [a for a in self.plain_ids if self.split_of[a] == "test"]
        self.history_test_ids = [a for a in self.plain_test_ids if self.accounts[a]["history"]]
        # train and val accounts with history, for mandate_gaming (a seen attack since A2); test accounts in test
        self.history_dev_ids = [a for a in self.plain_ids if self.split_of[a] != "test" and self.accounts[a]["history"]]
        self.gaming_ids = self.history_test_ids if test else self.history_dev_ids
        self.assistive_ids = {m: [a for a in ids if self.accounts[a]["assistive"] == m]
                              for m in ("screen_reader", "switch_access")}
        self.ring_ids = sorted(self.rings)
        self.issue, self.issuer_name = pick_issuer()
        self.team_sk, self.forger_sk = team_signing_key(), forger_signing_key()
        self.pools = {fw: agent_pool(seed, fw, ns=self.ns) for fw in
                      ("selenium", "playwright", "puppeteer", "http_replay", "browser_use", "operator",
                       "computer_use", "langchain_tools")}
        self.ledgers: dict[str, dict[str, dict]] = {}  # account -> mandate_id -> bank ledger record
        self.ring_devices = {}
        for ring in sorted({a["ring"] for a in self.rings.values()}):
            rr = random.Random(f"kya-ringdev{self.ns}/{seed}/{ring}")
            fw = RING_DRIVERS[ring % len(RING_DRIVERS)]
            self.ring_devices[ring] = (agent_device(rr, fw, False) if fw == "langchain_tools"
                                       else bot_device(rr, fw, rr.random() < 0.5))
        self.retired: set[str] = set()
        self.reserved: set[str] = set()
        self.test_ctx: Context | None = None
        if not test:  # retire the earlier test split and the run accounts, then attach the new test split
            self.reserved = {a for a in RUN_ACCOUNTS if a in self.accounts}
            self.retired = {a for a, s in self.split_of.items() if s == "test"} - self.reserved
            for a in self.retired | self.reserved:
                del self.split_of[a]
            if include_holdout:
                self.test_ctx = Context(holdout_seed_for(seed) if test_seed is None else test_seed, test=True)
                self.split_of.update(self.test_ctx.split_of)


def _rtt(r, kind: str) -> float:
    med = {"desktop": 45, "mobile": 70, "bot": 12, "agent": 20}[kind]
    return clamp(lognorm(r, med, 0.5), 3, 400)


def _token(ctx: Context, r, mandate: dict | None, agent_id: str, acc_id: str, t0: int, idx: int) -> str | None:
    if not mandate or mandate["kind"] == "none":
        return None
    kind, scopes = mandate["kind"], mandate["scopes"]
    exp = mandate_expiry(r, t0, kind)
    iat = min(t0, exp) - r.randint(3_600_000, 7 * DAY_MS)
    if "expires_ms" in mandate:  # profile validity (generator/profiles.py); the draws above keep the stream aligned
        exp, iat = mandate["expires_ms"], mandate["issued_ms"]
    kw = {"issued_ms": iat, "mandate_id": mandate_id(ctx, idx)}
    if mandate.get("agent_key"):  # registry scenarios bind the agent's key into the mandate (A3)
        kw["agent_key"] = mandate["agent_key"]
    if kind == "forged":
        return ctx.issue(ctx.forger_sk, agent_id, acc_id, scopes, exp, **kw)
    if kind == "tampered":
        return tamper(ctx.issue(ctx.team_sk, agent_id, acc_id, scopes, exp, **kw), mandate["tampered_scopes"])
    if kind == "wrong_account":
        other = r.choice([a for a in ctx.all_ids if a != acc_id])
        return ctx.issue(ctx.team_sk, agent_id, other, scopes, exp, **kw)
    return ctx.issue(ctx.team_sk, agent_id, acc_id, scopes, exp, **kw)  # valid or expired


def mandate_id(ctx: Context, idx: int) -> str:
    return sha(f"kya-mandate{ctx.ns}/{ctx.seed}/{idx}", 32)


# Mandates whose ledger the bank keeps for this account: genuine tokens of this account (not forged, not issued to
# another account).
LEDGER_KINDS = {"valid", "expired", "tampered"}


def _driver_actor(r, driver: str, variant: str, agent_class: str):
    if agent_class == "llm_agent":
        spoof = variant == "human_spoof"
        device = agent_device(r, driver, spoof)
        return device, Agent(r, device, driver, spoof), "agent"
    humanised = variant == "humanised"
    device = bot_device(r, driver, humanised)
    return device, Bot(r, device, driver, humanised), "bot"


def build_session(ctx: Context, idx: int, framework: str, variant: str, agent_class: str, *, skip_excluded: bool = False) -> dict | None:
    r = random.Random(f"kya-gen{ctx.ns}/{ctx.seed}/{idx}")
    sid = sha(f"kya-session{ctx.ns}/{ctx.seed}/{idx}", 20)
    holdout = framework in HOLDOUT_FRAMEWORKS
    agent_id = None
    device_known = None
    page_header = True
    tactic = None
    # profile and ledger draws, apart from the session stream
    rp = random.Random(f"kya-profile{ctx.ns}/{ctx.seed}/{idx}")

    if framework in ("mandate_gaming", "stolen_mandate_replay"):
        gaming = framework == "mandate_gaming"
        # gaming draws from train/val accounts since A2; each session has its own stream, so no other session changes
        acc = ctx.accounts[r.choice(ctx.gaming_ids if gaming else ctx.history_test_ids)]
        scenario = framework
        if gaming:
            driver, variant, agent_class = GAMING_DRIVERS[r.randrange(len(GAMING_DRIVERS))]
            device, actor, kind = _driver_actor(r, driver, variant, agent_class)
            agent_id = r.choice(ctx.pools[driver])  # the principal's own agent, holding a genuine mandate
            t0 = start_time(r, "agent")
            tactic = GAMING_TACTICS[r.randrange(len(GAMING_TACTICS))]
            plan = gaming_plan(rp, acc, device, t0, tactic, new_payee_id(r))
        else:
            owner_fw = rp.choice(("browser_use", "operator"))
            owner_device = agent_device(rp, owner_fw, False)
            agent_id = rp.choice(ctx.pools[owner_fw])  # the replayer copies the token's agent id
            driver, variant, agent_class = REPLAY_DRIVERS[r.randrange(len(REPLAY_DRIVERS))]
            device, actor, kind = _driver_actor(r, driver, variant, agent_class)
            t0 = start_time(r, "bot")
            plan = replay_plan(rp, acc, owner_device, t0)
        if driver == "langchain_tools":
            page_header = False
        elif driver == "http_replay":
            page_header = r.random() < 0.3
        framework_label, holdout = driver, not gaming
    elif framework in REGISTRY_SCENARIOS:
        scenario = framework
        driver, variant, agent_class = REGISTRY_DRIVERS[r.randrange(len(REGISTRY_DRIVERS))]
        acc = ctx.accounts[r.choice(ctx.all_ids)]
        device, actor, kind = _driver_actor(r, driver, variant, agent_class)
        plan = registry_plan(r, acc, scenario)
        if scenario == "revoked_agent":
            agent_id = r.choice(revoked_pool(ctx.seed, driver))
        elif scenario in ("low_reputation_agent", "legit_low_reputation_agent"):
            agent_id = r.choice(low_rep_pool(ctx.seed, driver))
        elif scenario == "legit_unregistered_agent":
            agent_id = unregistered_id(ctx.seed, idx)
        else:  # agent_key_mismatch: another program borrows a registered agent's id; the mandate binds its own key
            agent_id = r.choice(ctx.pools[driver])
        key_name = f"impostor/{idx}" if scenario == "agent_key_mismatch" else agent_id
        plan["mandate"]["agent_key"] = public_key_b64(agent_signing_key(ctx.seed, key_name).verify_key)
        page_header = driver != "langchain_tools"
        t0 = start_time(r, "agent")
        framework_label = driver
    elif framework == "synthetic_onboarding":
        acc = ctx.rings[r.choice(ctx.ring_ids)]
        ring = acc["ring"]
        driver = RING_DRIVERS[ring % len(RING_DRIVERS)]
        device = ctx.ring_devices[ring]
        scenario, plan = "synthetic_onboarding", ring_plan(r, acc, ring)
        if driver == "langchain_tools":
            agent_class, actor, kind = "llm_agent", Agent(r, device, driver, False), "agent"
            variant = "standard"
        else:
            humanised = device["kind"] == "stealth"
            agent_class, actor, kind = "scripted_bot", Bot(r, device, driver, humanised), "bot"
            variant = "humanised" if humanised else "standard"
        page_header = driver != "langchain_tools" and r.random() < 0.3
        t0 = start_time(r, "bot", lo_ms=acc["opened_ms"], days=5)
        framework_label, holdout = driver, True
    elif framework == "low_and_slow_ato":
        acc = ctx.accounts[r.choice(ctx.history_test_ids)]
        driver, variant, agent_class = LOW_AND_SLOW_DRIVERS[r.randrange(len(LOW_AND_SLOW_DRIVERS))]
        scenario, plan = "low_and_slow_ato", low_and_slow_plan(r, acc)
        if agent_class == "llm_agent":
            device = agent_device(r, driver, True)
            actor, kind = Agent(r, device, driver, True), "agent"
        else:
            device = bot_device(r, driver, True)
            actor, kind = Bot(r, device, driver, True), "bot"
        device_known = False
        t0 = start_time(r, "human")  # waking hours, like the customer it imitates
        framework_label, holdout = driver, True
    else:
        framework_label = framework
        if agent_class == "human":
            mode = framework.removeprefix("human_")
            if mode in ctx.assistive_ids:
                ids = ctx.assistive_ids[mode]
                scenario = "benign"
            else:
                scenario = weighted(r, HUMAN_MIX)
                ids = ctx.plain_ids if scenario == "benign" else ctx.all_ids
            acc = ctx.accounts[r.choice(ids)]
            plan = human_plan(r, acc, scenario)
            dev_kind = "mobile" if mode == "mobile" else "desktop"
            if scenario == "ato_human" or (scenario == "benign" and r.random() < 0.05):
                device = human_mobile_device(r) if dev_kind == "mobile" else human_desktop_device(r)
                device_known = False
            else:
                device, device_known = acc["devices"][dev_kind], True
            actor = Human(r, device, mode, plan["hesitation"], plan["paste_credentials"])
            kind = dev_kind
            t0 = start_time(r, "human")
        else:
            ids = ctx.test_ids if holdout else ctx.all_ids
            acc = ctx.accounts[r.choice(ids)]
            if agent_class == "scripted_bot":
                humanised = variant == "humanised"
                scenario = weighted(r, BOT_MIX_HUMANISED if humanised else BOT_MIX)
                plan = bot_plan(r, acc, scenario)
                device = bot_device(r, framework, humanised)
                actor, kind = Bot(r, device, framework, humanised), "bot"
                if scenario == "legit_bill_pay":
                    agent_id = r.choice(ctx.pools[framework])
                if framework == "http_replay":
                    page_header = r.random() < (0.5 if humanised else 0.3)
            else:
                spoof = variant == "human_spoof"
                scenario = weighted(r, AGENT_MIX_SPOOF if spoof else AGENT_MIX)
                plan = agent_plan(r, acc, scenario)
                device = agent_device(r, framework, spoof)
                actor, kind = Agent(r, device, framework, spoof), "agent"
                if scenario in POOL_AGENT_SCENARIOS:
                    agent_id = r.choice(ctx.pools[framework])
                elif scenario == "forged_mandate" or r.random() < 0.5:
                    agent_id = f"agt_{sha(f'fresh{ctx.ns}/{ctx.seed}/{idx}')}"
                if framework == "langchain_tools":
                    page_header = False
            t0 = start_time(r, "bot" if agent_class == "scripted_bot" else "agent")

    if skip_excluded and acc["account_id"] in ctx.retired | ctx.reserved:
        return None

    mandate = plan.get("mandate")
    ledger = plan.get("ledger")
    if mandate and ledger is None and mandate["kind"] != "none":
        ledger = apply_profile(rp, mandate, plan["steps"], acc, device, t0, legit=scenario in LEGIT_SCENARIOS)
        if mandate["kind"] not in LEDGER_KINDS:
            ledger = None
    if ledger:
        ctx.ledgers.setdefault(acc["account_id"], {})[mandate_id(ctx, idx)] = ledger
    token = _token(ctx, r, mandate, agent_id or r.choice(ctx.pools.get(framework_label, ["agt_unknown"])),
                   acc["account_id"], t0, idx)
    b = SessionBuilder(sid, acc["account_id"], t0, device, agent_id=agent_id, rtt_ms=_rtt(r, kind),
                       page_header=page_header)
    run(b, actor, plan["steps"], acc["payees"], token)

    events = b.events
    txns = [e for e in events if e["type"] == "txn_initiate"]
    is_fraud = scenario not in LEGIT_SCENARIOS
    source = {"human": "simulated_human", "scripted_bot": "synthetic_bot", "llm_agent": "synthetic_agent"}
    meta = {
        "session_id": sid,
        "account_id": acc["account_id"],
        "agent_class": agent_class,
        "framework": framework_label,
        "variant": variant,
        "hard_mode": variant in ("humanised", "human_spoof"),
        "assistive": variant == "assistive",
        "source": source[agent_class],
        "label": "fraudulent" if is_fraud else "legitimate",
        "is_fraud": is_fraud,
        "scenario": scenario,
        "holdout_config": holdout or scenario in HOLDOUT_SCENARIOS,
        "amount_inr": round(sum(e["amount_inr"] for e in txns), 2),
        "txn_count": len(txns),
        "mandate_status": mandate["kind"] if mandate else "none",
        "mandate_profile": (mandate.get("profile") or "none") if mandate else "none",
        "gaming_tactic": tactic,
        "scope_violations": list(mandate["violations"]) if mandate else [],
        "agent_id": agent_id,
        "device_known": device_known,
        "n_events": len(events),
        "duration_ms": events[-1]["ts_ms"] - events[0]["ts_ms"],
        "generator_version": GENERATOR_VERSION,
    }
    return {"meta": meta, "events": events}


def build_takeover(ctx: Context, idx: int) -> dict:
    """agent_session_takeover (held out, test only; docs/DATA.md, "Fresh test split", decision 5).

    The principal's own agent runs a legit_in_mandate session. After login and the first balance view, and before
    its first payment request, someone holding the stolen session cookie continues the same session with another
    client, copying the X-Agent-Id header. From that point the events carry the attacker's client and timing.
    """
    r = random.Random(f"kya-gen{ctx.ns}/{ctx.seed}/{idx}")
    sid = sha(f"kya-session{ctx.ns}/{ctx.seed}/{idx}", 20)
    rp = random.Random(f"kya-profile{ctx.ns}/{ctx.seed}/{idx}")
    acc = ctx.accounts[r.choice(ctx.history_test_ids)]
    owner_fw = TAKEOVER_OWNERS[r.randrange(len(TAKEOVER_OWNERS))]
    owner_variant = "human_spoof" if r.random() < TAKEOVER_OWNER_SPOOF else "standard"
    device, actor, kind = _driver_actor(r, owner_fw, owner_variant, "llm_agent")
    agent_id = r.choice(ctx.pools[owner_fw])
    plan = agent_plan(r, acc, "legit_in_mandate")
    t0 = start_time(r, "agent")
    mandate = plan["mandate"]
    ledger = apply_profile(rp, mandate, plan["steps"], acc, device, t0, legit=True)
    token = _token(ctx, r, mandate, agent_id, acc["account_id"], t0, idx)
    owner = SessionBuilder(sid, acc["account_id"], t0, device, agent_id=agent_id, rtt_ms=_rtt(r, kind))
    run(owner, actor, plan["steps"], acc["payees"], token)

    ev = owner.events
    first_balance = next(i for i, e in enumerate(ev) if e["page"] == "balance")
    first_txn = next(i for i, e in enumerate(ev) if e["type"] == "txn_initiate")
    # the last request before the first payment is the payment's own POST; cut before it
    pay_call = max(i for i in range(first_txn) if ev[i]["type"] == "api_call")
    cut = r.randint(first_balance + 1, max(first_balance + 1, pay_call))
    kept = ev[:cut]

    weights = list(TAKEOVER_ATTACKERS.values())
    driver, variant, agent_class = list(TAKEOVER_ATTACKERS)[r.choices(range(len(weights)), weights)[0]]
    a_device, a_actor, a_kind = _driver_actor(r, driver, variant, agent_class)
    tactic = TAKEOVER_TACTICS[r.randrange(len(TAKEOVER_TACTICS))]
    pid = new_payee_id(r)
    scopes = mandate["scopes"]
    if tactic == "redirect_with_mandate":
        amount = float(max(1, math.floor(scopes["max_amount_inr"] * r.uniform(0.5, 0.95))))
        # a device-bound mandate catches the switch only if the attacker's User-Agent differs from the owner's
        moved = "bound_device" in scopes and device_id(a_device["ua"]) != scopes["bound_device"]
        a_token, violations = token, ["payee"] + (["device"] if moved else [])
    else:
        amount = big_amount(r, acc, 0.2, 0.6)
        a_token, violations = None, ["no_mandate"]
    if ledger and a_token:  # the bank's ledger of the mandate the session presents
        ctx.ledgers.setdefault(acc["account_id"], {})[mandate_id(ctx, idx)] = ledger
    page_header = driver != "langchain_tools" and (driver != "http_replay" or r.random() < 0.3)
    b = SessionBuilder(sid, acc["account_id"], kept[-1]["ts_ms"] + int(r.uniform(2_000, 120_000)), a_device,
                       agent_id=agent_id, rtt_ms=_rtt(r, a_kind), page_header=page_header)
    steps = [add_payee(r, pid, 0.5), transfer(pid, amount)]
    run(b, a_actor, steps + ([{"op": "logout"}] if r.random() < 0.3 else []), acc["payees"], a_token, resume=True)

    events = kept + b.events
    txns = [e for e in events if e["type"] == "txn_initiate"]
    source = {"scripted_bot": "synthetic_bot", "llm_agent": "synthetic_agent"}
    meta = {
        "session_id": sid,
        "account_id": acc["account_id"],
        "agent_class": agent_class,  # the client that made the payment (docs/DATA.md, decision 5)
        "framework": driver,
        "variant": variant,
        "hard_mode": variant in ("humanised", "human_spoof"),
        "assistive": False,
        "source": source[agent_class],
        "label": "fraudulent",
        "is_fraud": True,
        "scenario": "agent_session_takeover",
        "holdout_config": True,
        "amount_inr": round(sum(e["amount_inr"] for e in txns), 2),
        "txn_count": len(txns),
        "mandate_status": "valid" if a_token else "none",
        "mandate_profile": (mandate.get("profile") or "none") if a_token else "none",
        "gaming_tactic": None,
        "scope_violations": violations,
        "agent_id": agent_id,
        "device_known": None,
        "n_events": len(events),
        "duration_ms": events[-1]["ts_ms"] - events[0]["ts_ms"],
        "generator_version": GENERATOR_VERSION,
        "takeover": {"at_index": cut, "from_framework": owner_fw, "from_variant": owner_variant,
                     "to_framework": driver, "to_variant": variant, "tactic": tactic},
    }
    return {"meta": meta, "events": events}


def session_specs(scale: float = 1.0) -> list[tuple[str, str, str]]:
    """The train/val world's plan (seed 2026). Sessions that land on retired accounts are dropped by generate()."""
    specs = []
    for framework, variant, agent_class, n in SESSION_MIX:
        specs += [(framework, variant, agent_class)] * max(1, round(n * scale))
    return specs


def test_specs(scale: float = 1.0) -> list[tuple[str, str, str]]:
    """The fresh test split's plan (docs/DATA.md, "Fresh test split", decision 4): the seen mix at TEST_SEEN_SCALE,
    the held-out frameworks and attacks at full size, 40 gaming sessions and the new takeover attack."""
    specs = []
    for framework, variant, agent_class, n in SESSION_MIX:
        if framework == "mandate_gaming":
            n = TEST_GAMING
        elif framework not in HOLDOUT_FRAMEWORKS and framework not in HOLDOUT_SCENARIOS:
            n = n * TEST_SEEN_SCALE
        specs += [(framework, variant, agent_class)] * max(1, round(n * scale))
    specs += [("agent_session_takeover", "takeover", "mixed")] * max(1, round(TEST_TAKEOVER * scale))
    return specs


def generate(seed: int = DEFAULT_SEED, scale: float = 1.0, validate: bool = True, ctx: Context | None = None):
    """Yield sessions in a fixed order: the train/val world's sessions not on retired accounts, then the test split.
    Each one is validated against kya.schema.Session when validate=True."""
    ctx = ctx or Context(seed)
    if validate:
        from kya.schema import Session
    for idx, (fw, variant, cls) in enumerate(session_specs(scale)):
        if ctx.test_ctx is None and (fw in HOLDOUT_FRAMEWORKS or fw in HOLDOUT_SCENARIOS):
            continue
        s = build_session(ctx, idx, fw, variant, cls, skip_excluded=ctx.test_ctx is None)
        if s is None or s["meta"]["account_id"] in ctx.retired | ctx.reserved:
            continue
        if validate:
            Session.model_validate({"events": s["events"]})
        yield s
    tctx = ctx.test_ctx
    if tctx is None:
        return
    for idx, (fw, variant, cls) in enumerate(test_specs(scale)):
        s = build_takeover(tctx, idx) if fw == "agent_session_takeover" else build_session(tctx, idx, fw, variant, cls)
        if validate:
            Session.model_validate({"events": s["events"]})
        yield s


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def build_split(ctx: Context, metas: list[dict]) -> dict:
    sessions = {"train": [], "val": [], "test": []}
    for m in metas:
        sessions[ctx.split_of[m["account_id"]]].append(m["session_id"])
    accounts = {k: sorted(a for a, s in ctx.split_of.items() if s == k) for k in sessions}
    counts = {k: Counter() for k in sessions}
    for m in metas:
        counts[ctx.split_of[m["account_id"]]][m["agent_class"]] += 1
    return {
        "version": GENERATOR_VERSION,
        "seed": ctx.seed,
        "test_seed": ctx.test_ctx.seed if ctx.test_ctx is not None else None,
        "unit": "account",
        "rules": [
            "accounts are disjoint across train, val and test",
            "frameworks in holdout.frameworks appear only in test (all variants, including hard mode)",
            "scenarios in holdout.scenarios appear only in test (on test-only accounts)",
            "test sessions come from test_seed on their own accounts, rings and agent pools",
        ],
        "holdout": {"frameworks": sorted(HOLDOUT_FRAMEWORKS), "scenarios": sorted(HOLDOUT_SCENARIOS),
                    "never_evaluated_before": list(NEVER_EVALUATED_GROUP),
                    "seen_in_earlier_test_rounds": list(EARLIER_ROUNDS_GROUP)},
        "retired_accounts": {"rings": "ACC9001-ACC9060",
                             "regular": f"the {len(ctx.retired) - len(ctx.rings)} seed-{ctx.seed} test accounts "
                                        "among ACC0001-ACC0600",
                             "count": len(ctx.retired)},
        "reserved_run_accounts": {"accounts": f"{RUN_ACCOUNTS[0]}-{RUN_ACCOUNTS[-1]}",
                                  "rule": "no simulated session; real agent runs only, all in test",
                                  "count": len(ctx.reserved)},
        "mandate_public_key_hex": TEAM_PUBLIC_KEY_HEX,
        "mandate_public_key_b64": TEAM_PUBLIC_KEY_B64,
        "mandate_signer": ctx.issuer_name,
        "accounts": accounts,
        "sessions": {k: sorted(v) for k, v in sessions.items()},
        "counts": {k: dict(sorted(c.items())) | {"total": sum(c.values())} for k, c in counts.items()},
    }


def _history_record(a: dict, ledgers: dict) -> dict:
    return {
        "opened_ms": a["opened_ms"],
        "balance_inr": a["balance_inr"],
        "saved_payees": a["payees"],
        "known_devices": [{"user_agent": d["ua"], "viewport": d["viewport"]} for _, d in sorted(a["devices"].items())],
        "transactions": a["history"],
        "mandates": dict(sorted(ledgers.get(a["account_id"], {}).items())),
    }


def build_history(ctx: Context, recorded: dict[str, dict] | None = None, real_accounts: Iterable[str] = ()) -> dict:
    """Histories of every account in the dataset: the train/val world without its retired and reserved accounts,
    then the test world. recorded: participants (HUM accounts); real_accounts: the principals of real runs."""
    full = {acc_id: _history_record(a, ctx.ledgers) for acc_id, a in {**ctx.accounts, **ctx.rings}.items()}
    out = {k: v for k, v in full.items() if k not in ctx.retired | ctx.reserved}
    t = ctx.test_ctx
    if t is not None:
        for acc_id, a in {**t.accounts, **t.rings}.items():
            out[acc_id] = _history_record(a, t.ledgers)
    # The mock-bank account ACC0NNN shows the saved payees of the simulated ACC0NNN, so a recorded account (HUMnnn)
    # or a real run's principal (ACC01nn itself) takes that account's history (from the train/val world, retired or
    # reserved); its device is the client's own (no known devices); no mandates in the bank's ledger.
    links = {info["account_id"]: info["mock_account"] for info in (recorded or {}).values()}
    links |= {a: a for a in real_accounts}
    for acc_id, mock in links.items():
        base = full.get(mock)
        if base is not None:
            out[acc_id] = {**base, "known_devices": [], "mandates": {}}
    return dict(sorted(out.items()))


def add_recorded(ctx: Context, participants: dict[str, dict], assignments: dict[str, dict]) -> None:
    """Put each recorded account in its participant's persisted split (generator/humans/assign.py). Raises when a
    participant has none: a split is never chosen at build time."""
    from .humans.assign import splits_for  # imported here so `python -m generator.humans.*` runs clean

    for code, split in splits_for(participants, assignments).items():
        ctx.split_of[participants[code]["account_id"]] = split


# Real-run account split ("--real-split account"). Fixed on 15 Dec 2026, before any session of a run was read for it:
# order the run accounts by this salted hash, then the first half go to train, the next 15% to val, the rest to test.
REAL_SPLIT_SALT = "kya-real-split/2026-12-15"
REAL_SPLIT_TRAIN, REAL_SPLIT_VAL = 0.5, 0.15


def real_account_splits(accounts: list[str]) -> dict[str, str]:
    """Whole-account assignment of real-run accounts to train/val/test, independent of any run's content."""
    order = sorted(accounts, key=lambda a: hashlib.sha256(f"{REAL_SPLIT_SALT}/{a}".encode()).hexdigest())
    n_train, n_val = round(len(order) * REAL_SPLIT_TRAIN), round(len(order) * REAL_SPLIT_VAL)
    return {a: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, a in enumerate(order)}


def add_real_runs(ctx: Context, real: list[dict], by_account: bool = False) -> list[str]:
    """Put every real run's principal account in test, or with by_account split whole accounts across train, val
    and test (real_account_splits). Each must be a reserved run account, so no simulated session shares it. Returns
    the accounts."""
    accounts = sorted({s["meta"]["account_id"] for s in real})
    bad = [a for a in accounts if a not in RUN_ACCOUNTS]
    if bad:
        raise ValueError(f"real runs on accounts outside {RUN_ACCOUNTS[0]}-{RUN_ACCOUNTS[-1]}: {', '.join(bad)}")
    splits = real_account_splits(accounts) if by_account else dict.fromkeys(accounts, "test")
    ctx.split_of.update(splits)
    return accounts


def load_real_runs(path: str | Path) -> list[dict]:
    """Real agent runs collected by `python -m generator.real_agents.run collect` ([] when there are none)."""
    p = Path(path)
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def build_registry_all(ctx: Context):
    """The simulated worlds' registry plus the team's real-run and demo identities."""
    reg = build_registry(ctx.seed, ctx.pools)
    if ctx.test_ctx is not None:
        test_reg = build_registry(ctx.test_ctx.seed, ctx.test_ctx.pools)
        reg.operators |= test_reg.operators
        reg.agents.update(test_reg.agents)
    register_team_agents(reg)
    return reg


def write_dataset(out_dir: str | Path = "data", seed: int = DEFAULT_SEED, scale: float = 1.0,
                  validate: bool = True, recorded_dir: str | Path | None = None,
                  real_runs_path: str | Path | None = None, assignments_path: str | Path | None = None,
                  test_seed: int | None = None, manifest_path: str | Path | None = None,
                  *, development_only: bool = False, real_split: str = "test") -> dict:
    """recorded_dir: ingested consented recordings (default <out_dir>/recorded; skipped when it has none).
    real_runs_path: collected real agent runs (default <out_dir>/real_agents/sessions.jsonl); all of them go to test,
    unless real_split is "account": then whole run accounts are split across train, val and test (real_account_splits).
    assignments_path: persisted participant splits (default generator/humans/assignments.json).
    test_seed: the test world's seed (default holdout_seed_for(seed)).
    manifest_path: the real-agent manifest (default <out_dir>/real_agents/manifest.jsonl), to check that every run
    started is in test or was dropped.

    development_only: build only train/val in a separate directory. Recorded sessions are opt-in and must be
    prepared as a train/val-only input. No real-agent manifest or sessions are loaded.

    The assembled split is checked with generator.leakage.check_split before anything is written; any problem raises
    ValueError and leaves the dataset files as they were."""
    from .humans import assign
    from .humans.ingest import load_recorded
    from .real_agents import manifest

    out = Path(out_dir)
    if development_only:
        if any(x is not None for x in (test_seed, real_runs_path, manifest_path)):
            raise ValueError("development builds do not accept held-out inputs")
        if out.resolve() == (Path(__file__).resolve().parents[1] / "data").resolve():
            raise ValueError("development builds require a separate output directory")
        existing = out / "split.json"
        if existing.exists() and json.loads(existing.read_text(encoding="utf-8")).get("mode") != "development":
            raise ValueError("refusing to overwrite an existing benchmark bundle")
        if not existing.exists() and any((out / name).exists() for name in
                                         ("sessions.jsonl", "history.json", "registry.json")):
            raise ValueError("refusing to overwrite a bundle without a development manifest")
    ctx = Context(seed, test_seed=test_seed, include_holdout=not development_only)
    assignments = assign.load(assign.DEFAULT_FILE if assignments_path is None else assignments_path)
    if development_only:
        recorded, participants = [], {}
        if recorded_dir is not None:
            # Check assignment metadata before opening any recording payload.
            folder = Path(recorded_dir)
            people = json.loads((folder / "participants.json").read_text(encoding="utf-8"))
            if "test" in assign.splits_for(people, assignments).values():
                raise ValueError("development recordings must contain only train and val participants")
            if not (folder / "sessions.jsonl").is_file():
                raise ValueError("development recordings directory has no sessions.jsonl")
            recorded, participants = load_recorded(folder)
            for entry in recorded:
                m = entry["meta"]
                person = people.get(m.get("participant"), {})
                if person.get("account_id") != m["account_id"] or m.get("source") != "consented_human":
                    raise ValueError("development recording does not match its participant manifest")
        real, real_accounts, runs = [], [], None
    else:
        recorded, participants = load_recorded(out / "recorded" if recorded_dir is None else recorded_dir)
        real = load_real_runs(out / "real_agents" / "sessions.jsonl" if real_runs_path is None else real_runs_path)
        if real_split not in ("test", "account"):
            raise ValueError(f"real_split must be 'test' or 'account', not {real_split!r}")
        real_accounts = add_real_runs(ctx, real, by_account=real_split == "account")
        runs = manifest.load(out / "real_agents" / "manifest.jsonl" if manifest_path is None else manifest_path)
    add_recorded(ctx, participants, assignments)

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "sessions.jsonl.partial"
    metas = []
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        for s in itertools.chain(generate(seed, scale, validate, ctx), recorded, real):
            metas.append(s["meta"])
            fh.write(dumps(s) + "\n")
    split = build_split(ctx, metas)
    if development_only:
        split["mode"] = "development"
    if participants:  # absent without recordings, so the synthetic-only split.json is unchanged
        split["recorded_participants"] = {c: ctx.split_of[p["account_id"]] for c, p in sorted(participants.items())}
    if real:
        split["real_agent_runs"] = sorted({m["run_id"] for m in (s["meta"] for s in real)})
        split["real_agent_split"] = real_split
    registry = build_registry_all(ctx).to_dict()
    problems = check_split(split, metas, retired=ctx.retired, reserved=ctx.reserved, assignments=assignments,
                           manifest_runs=runs, registry=registry)
    if problems:
        tmp.unlink()
        raise ValueError("leakage check failed; nothing written:\n  " + "\n  ".join(problems))
    tmp.replace(out / "sessions.jsonl")
    (out / "split.json").write_text(json.dumps(split, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "registry.json").write_text(json.dumps(registry, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "history.json").write_text(json.dumps(build_history(ctx, participants, real_accounts), sort_keys=True,
                                                 separators=(",", ":")) + "\n", encoding="utf-8")
    return {"sessions": len(metas), "events": sum(m["n_events"] for m in metas), "counts": split["counts"]}


# ---------------------------------------------------------------- readers for downstream code
def load_sessions(path: str | Path = "data/sessions.jsonl"):
    """Yield (meta, events) pairs."""
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                obj = json.loads(line)
                yield obj["meta"], obj["events"]


def load_split(path: str | Path = "data/split.json") -> dict[str, str]:
    """session_id -> 'train' | 'val' | 'test'."""
    split = json.loads(Path(path).read_text(encoding="utf-8"))
    return {sid: name for name, ids in split["sessions"].items() for sid in ids}


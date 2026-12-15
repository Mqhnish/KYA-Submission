"""Build a new development bundle from an isolated export and matched synthetic banking tasks."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from generator.agents import Agent
from generator.bots import Bot
from generator.core import SessionBuilder
from generator.dataset import _history_record, dumps
from generator.flows import run
from generator.humans.model import Human
from generator.keys import TEAM_PUBLIC_KEY_B64, team_signing_key
from generator.leakage import check_split
from generator.registry import build_registry
from generator.scenarios import agent_pool, human_plan, make_accounts, scopes_for, sha, start_time
from kya.mandate import issue_mandate
from kya.registry import AgentRegistry
from kya.schema import Session

PARTS = {"train": (26121501, 2000), "val": (26121502, 3000)}
TARGETS = {"train": 12000, "val": 3000}
SOURCES = {"human": "simulated_human", "scripted_bot": "synthetic_bot", "llm_agent": "synthetic_agent"}


def development_manifest(path):
    manifest = json.loads((path / "split.json").read_text())
    for field in ("sessions", "accounts"):
        groups = manifest[field]
        if {k for k, ids in groups.items() if ids} != set(PARTS):
            raise ValueError("need isolated train and val only")
        ids = groups["train"] + groups["val"]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate or overlapping {field}")
    if any(part not in PARTS for part in manifest.get("recorded_participants", {}).values()):
        raise ValueError("reserved participant")
    if manifest["mandate_public_key_b64"] != TEAM_PUBLIC_KEY_B64:
        raise ValueError("incompatible mandate issuer")
    return manifest


def checked_rows(path, manifest):
    """Verify leading ID before decoding the rest of each compact generator record."""
    pending = {sid: part for part in PARTS for sid in manifest["sessions"][part]}
    with (path / "sessions.jsonl").open("rb") as fh:
        for line in fh:
            match = re.match(rb'\{"meta":\{"session_id":"([^"]+)"', line)
            part = pending.pop(match[1].decode(), None) if match else None
            if not part:
                raise ValueError("unexpected or duplicate session")
            row = json.loads(line)
            m = row["meta"]
            if m["session_id"] != match[1].decode() or m["account_id"] not in manifest["accounts"][part]:
                raise ValueError("session identity mismatch")
            if m["source"] == "consented_human":
                if manifest["recorded_participants"].get(m["participant"]) != part:
                    raise ValueError("recording assignment mismatch")
            yield part, row
    if pending:
        raise ValueError("incomplete development export")


class SharedBrowser(Bot):
    """Use the same input driver for scripts and simulated planning controllers."""
    def __init__(self, rng, device, driver, paced, planning):
        super().__init__(rng, device, driver, paced)
        self.planner = Agent(rng, device, "browser_use", paced) if planning else None

    def before(self, b, kind):
        if self.planner:
            self.planner.before(b, kind)
        else:
            super().before(b, kind)

    def on_page(self, b, page):
        super().on_page(b, page)
        if self.planner:
            self.planner.remaining = 0


def matched_group(seed, index, acc, pool):
    """Three counterfactual versions of one task. Assign the label to the controller at payment."""
    group = sha(f"matched/{seed}/{index}", 24)
    r = random.Random(group)
    task = r.choices(["benign", "ato_human", "app_scam"], [6, 2, 2])[0]
    plan = human_plan(r, acc, task)
    steps = plan["steps"]
    driver = r.choice(("playwright", "puppeteer"))
    paced = r.random() < .25
    mode = acc["assistive"] or "desktop"
    device = acc["devices"]["desktop"]
    t0, rtt = start_time(r, "human"), r.uniform(10, 150)
    fraud = task != "benign"
    account = acc["account_id"]
    has_payment = any(s["op"] in ("transfer", "pay") for s in steps)
    scopes = scopes_for(r, steps)
    # Delegated ATO has no authority. In a redirected task the intended payee is still the saved one.
    if task == "app_scam":
        scopes["allowed_payees"] = acc["payees"][:1]
    delegated = has_payment and task != "ato_human"
    aid = r.choice(pool)
    handoff = has_payment and r.random() < .15
    for cls, source in SOURCES.items():
        sid = sha(f"{group}/{cls}", 20)
        rng = random.Random(sid)
        person = Human(rng, device, mode, plan["hesitation"], plan["paste_credentials"])
        human = cls == "human"
        actor = person if human else SharedBrowser(rng, device, driver, paced, cls == "llm_agent")
        agent_id = aid if delegated and not human else None
        token = None
        if agent_id:
            token = issue_mandate(team_signing_key(), agent_id, account, scopes, t0 + 86400000,
                                   issued_ms=t0 - 1000, mandate_id=sha("mandate/" + sid, 32))
        b = SessionBuilder(sid, account, t0, device, agent_id=agent_id, rtt_ms=rtt)
        if handoff and not human:
            # The person enters credentials. The delegate controls the payment.
            actor.login = person.login
        run(b, actor, steps, acc["payees"], token)
        events = b.events
        txns = [e for e in events if e["type"] == "txn_initiate"]
        scenario = {"benign": "routine", "ato_human": "account_takeover", "app_scam": "redirect"}[task]
        meta = dict(session_id=sid, account_id=account, agent_class=cls, source=source, matched_group=group,
                    framework="human_" + mode if human else driver, variant="matched",
                    handoff=handoff and not human, assistive=human and mode != "desktop",
                    hard_mode=paced and not human, is_fraud=fraud, label="fraudulent" if fraud else "legitimate",
                    scenario="matched_" + scenario, holdout_config=False, agent_id=agent_id,
                    mandate_status="valid" if token else "none", mandate_profile="none",
                    scope_violations=["payee"] if token and task == "app_scam" else [],
                    txn_count=len(txns), amount_inr=round(sum(e["amount_inr"] for e in txns), 2),
                    n_events=len(events), duration_ms=events[-1]["ts_ms"] - events[0]["ts_ms"])
        yield {"meta": meta, "events": events}


def build(source: Path, out: Path, targets=TARGETS):
    manifest = development_manifest(source)
    if manifest.get("mode") == "matched-development":
        raise ValueError("use the original development export")
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    registry = AgentRegistry.load(source / "registry.json")
    history = json.loads((source / "history.json").read_text())
    # HUMnnn and ACC00nn share history. Keep the recording, exclude the simulation.
    aliases = {f"ACC{int(a[3:]):04d}" for p in PARTS for a in manifest["accounts"][p] if a.startswith("HUM")}
    split = {k: manifest[k] for k in ("mandate_public_key_b64", "recorded_participants", "real_agent_split")}
    split.update(mode="matched-development", sessions={p: [] for p in PARTS}, accounts={}, counts={},
                 seeds={p: seed for p, (seed, _) in PARTS.items()}, unit="account")
    metas, accounts = [], {p: set() for p in PARTS}
    counts = {p: Counter() for p in PARTS}
    excluded = Counter()

    def emit(part, row):
        m = row["meta"]
        Session.model_validate({"events": row["events"]})
        if any(e["session_id"] != m["session_id"] or e["account_id"] != m["account_id"] for e in row["events"]):
            raise ValueError("event identity mismatch")
        metas.append(m)
        accounts[part].add(m["account_id"])
        split["sessions"][part].append(m["session_id"])
        counts[part][m["agent_class"]] += 1
        fh.write(dumps(row) + "\n")

    with (out / "sessions.jsonl").open("x", encoding="utf-8") as fh:
        for part, row in checked_rows(source, manifest):
            if row["meta"]["account_id"] in aliases:
                if row["meta"]["source"] not in SOURCES.values():
                    raise ValueError("recorded account aliases another participant")
                excluded[part] += 1
                continue
            emit(part, row)
        for part, (seed, start) in PARTS.items():
            needed = targets[part] - len(split["sessions"][part])
            if needed <= 0:
                raise ValueError("target must exceed retained count")
            fresh = make_accounts(seed, min(1000, (needed + 2) // 3), start, "-matched")
            if set(fresh) & (set(history) | set().union(*accounts.values())):
                raise ValueError("new account collision")
            pool = agent_pool(seed, "shared_browser", ns="-matched")
            reg = build_registry(seed, {"shared_browser": pool})
            if set(pool) & registry.agents.keys():
                raise ValueError("agent collision")
            registry.operators.update(reg.operators)
            registry.agents.update({a: reg.agents[a] for a in pool})
            history.update({a: _history_record(v, {}) for a, v in fresh.items()})
            people = list(fresh.values())
            for i in range((needed + 2) // 3):
                group = list(matched_group(seed, i, people[i % len(people)], pool))
                for j in range(min(3, needed - 3*i)):
                    emit(part, group[(i+j) % 3])
            split["accounts"][part] = sorted(accounts[part])
            split["counts"][part] = dict(counts[part], total=len(split["sessions"][part]))
    problems = check_split(split, metas, registry=registry.to_dict())
    if problems:
        raise ValueError(f"development leakage check reported {len(problems)} problems")
    registry.save(out / "registry.json")
    used = set().union(*accounts.values())
    (out / "history.json").write_text(dumps({k: v for k, v in history.items() if k in used}))
    split["excluded_alias_sessions"] = dict(excluded)
    (out / "split.json").write_text(json.dumps(split, sort_keys=True))
    return split["counts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(build(args.source, args.out))

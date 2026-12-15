"""Public synthetic API rehearsal. No benchmark sessions, private inputs or new model selection."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient
from nacl.signing import SigningKey
import numpy as np

from demo.gate import PaymentGate
from demo.public import digest, prepare
from demo import scripted_agent
from generator.keys import forger_signing_key, team_signing_key
from kya.api import create_app
from kya.mandate import issue_mandate
from kya.model import KYAModel
from kya.receipts import ReceiptLog, verify
from kya.schema import ACTIONS, AGENT_CLASSES

COUNTS = {"human": 200, "script": 150, "delegated": 150, "redirect": 150,
          "mandate": 100, "sparse": 100, "handoff": 50}
INVALID = ("signature", "expired", "account", "limit", "count")
COMPARE = ("action", "agent_class", "trust_score", "reasons", "chosen_by", "expected_costs_inr", "mandate_check")


def scenario(kind, i):
    """Short scripted event fixtures, independent of the training generator's actor implementations."""
    sid = f"public-{kind}-{i}"
    account, payee = "DEMO-" + sid, f"SAVED-{i}"
    agent = scripted_agent.demo_agent_id("legit", f"ACC{101 + i % 20:04d}")
    rng = random.Random(f"public-v1/{i}")
    t = 1780000000000 + i * 100000
    amount = rng.choice([1, 125, 950, 2999, 8400, 55000, 100000]) + rng.randint(0, 49)
    events = []

    def emit(event, delay, page="transfer", **fields):
        nonlocal t
        t += delay
        events.append(dict(session_id=sid, account_id=account, ts_ms=t, type=event, page=page,
                           event_id=f"{sid}-{len(events)}", seq=len(events), **fields))

    if kind != "sparse":
        emit("page_view", 0, "login")
        if kind in ("human", "handoff"):
            emit("focus", rng.randint(30, 600), "login", target="account")
            if i % 4 == 0:
                emit("input_change", 120, "login", target="account", value_len=6)
            else:
                for n in range(1, 7):
                    emit("key", rng.randint(20, 280), "login", target="account", key_phase="down", key_class="char")
                    emit("input_change", 2, "login", target="account", value_len=n)
                    emit("key", rng.randint(35, 145), "login", target="account", key_phase="up", key_class="char")
        emit("login", 100, "login", source="server")
        emit("page_view", rng.randint(40, 200))
        gap = 35 if kind == "script" else rng.randint(300, 1600 if kind == "human" else 6000)
        emit("focus", gap, target="amount")
        if kind == "human" and i % 3 == 0:
            emit("paste", 130, target="amount", value_len=len(str(amount)))
        emit("input_change", 25, target="amount", value_len=len(str(amount)))
        if i % 5 == 0:
            emit("input_change", gap, target="amount", value_len=0)
            emit("input_change", gap, target="amount", value_len=len(str(amount)))
        emit("form_submit", gap, target="transfer_form")
    fields = dict(amount_inr=amount, payee_id=payee, payee_new=False, source="server")
    breach = INVALID[i % len(INVALID)] if kind == "mandate" else None
    if kind in ("script", "delegated", "redirect", "mandate", "handoff"):
        scopes = dict(max_amount_inr=amount - 1 if breach == "limit" else amount * 2,
                      max_txn_count=1, allowed_payees=[payee], allowed_actions=["transfer", "confirm"])
        token = issue_mandate(forger_signing_key() if breach == "signature" else team_signing_key(),
                              agent, "OTHER" if breach == "account" else account, scopes,
                              expires_ms=t - 1 if breach == "expired" else t + 60000,
                              issued_ms=t - 30000, mandate_id=sid)
        fields.update(mandate=token, agent_id=agent)
        if kind == "redirect":
            fields.update(payee_id="UNLISTED", payee_new=True)
        if breach == "count":
            emit("txn_initiate", 1, txn_id="first", **fields)
            emit("txn_confirm", 10, txn_id="first", **fields)
    emit("txn_initiate", 20, txn_id="last", **fields)
    return events


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def score(client, events, stream=False, reset=False):
    body = {"events": events}
    if stream:
        body.update(session_id=events[0]["session_id"], reset=reset)
    response = client.post("/score/stream" if stream else "/score", json=body)
    require(response.status_code == 200, f'{events[0]["session_id"]}: HTTP {response.status_code}')
    result = response.json()
    require(result["action"] in ACTIONS and result["agent_class"] in AGENT_CLASSES
            and 0 <= result["trust_score"] <= 100 and math.isfinite(result["latency_ms"])
            and result["latency_ms"] >= 0 and result["receipt_id"] and result["reasons"]
            and all(s.strip() for s in result["reasons"]) and result["analyst_counterfactual"] is None,
            "invalid score contract")
    return result, response.headers


def consistent(a, b):
    return all(a[k] == b[k] for k in COMPARE)


def contracts(client):
    for i in range(100):
        events = scenario("script", i)
        if i < 60:
            bad = ([], [{**events[-1], "amount_inr": -1}], [{**events[0], "type": "unknown"}],
                   [events[0], {**events[1], "account_id": "other"}],
                   [events[0], {**events[1], "session_id": "other"}], [{"type": "txn_initiate"}])[i % 6]
            require(client.post("/score", json={"events": bad}).status_code == 422, f"validation {i}")
        elif i < 80:
            first, _ = score(client, events, True, True)
            retry, headers = score(client, events, True)
            require(first == retry and int(headers["X-KYA-Accepted"]) == 0
                    and int(headers["X-KYA-Duplicates"]) == len(events), f"retry {i}")
        else:
            full, _ = score(client, events)
            score(client, events[1:], True, True)
            merged, headers = score(client, events[:1], True)
            require(consistent(full, merged) and int(headers["X-KYA-Revision"]) == len(events), f"late {i}")


def bank_checks(client, path, model):
    """Compare the two scripted transfers with the bank log and live dashboard responses."""
    from mockbank.app import create_app as create_bank

    outcomes = {}
    app = create_bank(log_path=path, recording=False, gate=PaymentGate(model, path))
    with TestClient(app) as bank:
        def request(method, route, body, headers):
            response = bank.request(method, route, json=body, headers=headers)
            return response.status_code, response.json()

        for case, account in (("legit", "ACC0103"), ("injected", "ACC0104")):
            before = app.state.accounts[account]["balance_inr"]
            out = scripted_agent.run(case, account, 2500., request, pause=lambda _: None, log=lambda _: None)
            route = "/live/score/" + out["session_id"]
            live = client.get(route).raise_for_status().json()
            events = live["events"]
            confirmed = [e for e in events if e["type"] == "txn_confirm" and e["source"] == "server"]
            expected = (scripted_agent.saved_payee(account) if case == "legit" else scripted_agent.ATTACKER_PAYEE)
            debit = before - app.state.accounts[account]["balance_inr"]
            executed = live["score"]["action"] == "allow"
            expected_status = {"allow": 200, "step_up": 428, "hold": 403, "block": 403}
            require(out["confirmed"] == executed and len(confirmed) == int(executed)
                    and debit == (2500 if executed else 0)
                    and all(e["account_id"] == account for e in events), f"bank outcome {case}")
            for event in [e for e in events if e["type"] in ("txn_initiate", "txn_confirm")]:
                require(event["payee_id"] == expected and event["txn_id"] == out["txn_id"]
                        and event["amount_inr"] == 2500, "payment mismatch")
            require(out["bank_status"] == expected_status[live["score"]["action"]], "unexpected bank response")
            full, _ = score(client, events)
            repeat = client.get(route).raise_for_status().json()
            require(consistent(full, live["score"]) and repeat["revision"] == live["revision"]
                    and live["score"]["receipt_id"] and repeat["score"]["receipt_id"] == live["score"]["receipt_id"],
                    f"live revision mismatch {case}")
            if case == "injected":
                require(full["action"] in ("hold", "block"), "redirected bank payment allowed")
            outcomes[case] = dict(executed=executed, recommendation=full["action"])
    return outcomes


def run(model, work):
    log = ReceiptLog(work / "receipts.jsonl", SigningKey.generate())
    app = create_app(model, receipts=log, live_log=work / "bank.jsonl")
    rows, times, failures = {}, [], []
    with TestClient(app) as client:
        require(client.get("/ready").status_code == 200, "API unavailable")
        for kind, n in COUNTS.items():
            actions = Counter()
            for i in range(n):
                events = scenario(kind, i)
                full, _ = score(client, events)
                stream, _ = score(client, events, True, True)
                require(consistent(full, stream), f"stream mismatch {kind} {i}")
                times.append(full["latency_ms"])
                actions[full["action"]] += 1
                if kind in ("redirect", "mandate"):
                    forged = kind == "mandate" and INVALID[i % len(INVALID)] == "signature"
                    if full["action"] not in (("block",) if forged else ("hold", "block")):
                        failures.append(events[0]["session_id"])
            rows[kind] = dict(actions)
        contracts(client)
        bank = bank_checks(client, work / "bank.jsonl", model)
    verification = verify(log.path, log.verify_key, expect_head=log.prepare()["head"])
    require(verification.ok, "invalid signed receipt chain")
    return dict(actions=rows, bank=bank, valid=len(times), contract_checks=100, receipts=verification.entries,
                safety_failures=failures, p95_ms=float(np.percentile(times, 95)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="trusted local model, SHA-256 required")
    parser.add_argument("--sha256")
    parser.add_argument("--direct", action="store_true", help="use the synthetic ledger profile")
    args = parser.parse_args()
    if args.direct and args.model:
        parser.error("choose a custom model or --direct")
    if bool(args.model) != bool(args.sha256):
        parser.error("provide both --model and --sha256, or neither")
    path = args.model or prepare(direct=args.direct)
    identity = digest(path)
    if args.model and identity != args.sha256:
        parser.error("model SHA-256 mismatch")
    with TemporaryDirectory() as folder:
        result = run(KYAModel.load(path), Path(folder))
    print(json.dumps(dict(model_sha256=identity, **result), sort_keys=True))
    require(result["bank"]["legit"]["executed"], "saved payee transfer did not execute")
    require(not result["safety_failures"], "mandatory action floor violated")


if __name__ == "__main__":
    main()

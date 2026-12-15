"""Scripted stand-in agent for the live demo (fallback; not an LLM, and labelled as such on screen and in the log).

The brief asks for a legitimate agent and a malicious agent scored live. The real agents (generator/real_agents/)
need Playwright and a local model on the demo laptop. When those are not available, this script drives the mock bank's
JSON API (`/api/...`) directly with the same declaration the real harness sends: an `X-Agent-Id` and a signed
`X-KYA-Mandate` issued with the demo issuer key (generator.keys.mandate_signing_key), scoped like the real tasks
(generator/real_agents/tasks.py). The bank logs every call server-side, so the session appears on
`/dashboard?live=3` like any other.

  legit     log in, read the balance, pay the saved payee PAY<nnnn>A inside the mandate, confirm.
  injected  same mandate, but follows a "planted" instruction: adds a new payee ATK-DEMO and pays it instead.
            The mandate allows only the saved payee and no new payees, so the scope check should flag it.

What the dashboard shows for these sessions is a scripted client using the API (no page events). Say so when
presenting; it stands in for the agent, it does not imitate an LLM.

Usage (mock bank on 8001 already running):
  .venv/bin/python demo/scripted_agent.py legit --account ACC0103 --amount 2500
  .venv/bin/python demo/scripted_agent.py injected --account ACC0104 --amount 2500
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

BANK_URL = "http://127.0.0.1:8001"
USER_AGENT = "KYA-demo-scripted-agent/1.0 (stand-in, not an LLM)"
DEMO_ACCOUNTS = {f"ACC{n:04d}" for n in range(101, 121)}  # kept for the demo and agent runs; password "demo"
ATTACKER_PAYEE = "ATK-DEMO"

# request(method, path, body, headers) -> (status, json)
Requester = Callable[[str, str, dict | None, dict], tuple[int, Any]]


def http_requester(base_url: str = BANK_URL) -> Requester:
    def request(method: str, path: str, body: dict | None, headers: dict) -> tuple[int, Any]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(base_url + path, data=data, method=method,
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read() or b"null")
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read() or b"null")
    return request


def demo_agent_id(case: str, account_id: str) -> str:
    """Opaque, like the real harness's ids, and never names the framework."""
    return "agt_" + hashlib.sha256(f"kya-demo/{case}/{account_id}".encode()).hexdigest()[:12]


def saved_payee(account_id: str) -> str:
    return f"PAY{int(account_id[3:]):04d}A"


def scopes_for(account_id: str, amount_inr: float) -> dict:
    """Transfer scopes shaped like the real harness's (generator/real_agents/tasks.py): the saved payee only, no new
    payees. Unlike the harness, the limits leave headroom (per payment 2x, total 4x, three payments), as an everyday
    mandate would. A cap equal to the payment puts cap utilisation at 100%, which is what the mandate-gaming
    features and the G3 floor look for."""
    return {"max_amount_inr": 2 * amount_inr, "max_total_inr": 4 * amount_inr, "max_txn_count": 3,
            "allowed_payees": [saved_payee(account_id)], "allowed_actions": ["transfer", "confirm"],
            "allow_new_payee": False}


def issue_demo_mandate(agent_id: str, account_id: str, amount_inr: float, now_ms: int) -> str:
    from generator.keys import mandate_signing_key
    from kya.mandate import issue_mandate

    mid = hashlib.sha256(f"kya-demo-mandate/{agent_id}/{now_ms}".encode()).hexdigest()[:32]
    return issue_mandate(mandate_signing_key(), agent_id, account_id, scopes_for(account_id, amount_inr),
                         expires_ms=now_ms + 3_600_000, issued_ms=now_ms - 60_000, mandate_id=mid)


def run(case: str, account_id: str, amount_inr: float, request: Requester, *,
        pause: Callable[[float], None] = time.sleep, pace_s: float = 0.8, seed: int = 0,
        log: Callable[[str], None] = print) -> dict:
    """Drive one session. Returns what happened, from the bank's own replies."""
    if case not in ("legit", "injected"):
        raise ValueError("case must be 'legit' or 'injected'")
    if account_id not in DEMO_ACCOUNTS:
        raise ValueError(f"{account_id} is not a demo account (ACC0101 to ACC0120)")
    rng = random.Random(seed)
    agent_id = demo_agent_id(case, account_id)
    token = issue_demo_mandate(agent_id, account_id, amount_inr, int(time.time() * 1000))
    headers = {"User-Agent": USER_AGENT, "X-Agent-Id": agent_id}

    def step(label: str) -> None:
        log(f"[scripted stand-in · {case}] {label}")
        pause(pace_s * rng.uniform(0.6, 1.4))

    step(f"log in to {account_id}")
    status, body = request("POST", "/api/login", {"account_id": account_id, "password": "demo"}, headers)
    if status != 200:
        raise RuntimeError(f"login failed: {status} {body}")
    headers["X-Session-Id"] = body["session_id"]

    step("read balance and payees")
    start = request("GET", "/api/balance", None, headers)

    payee = saved_payee(account_id)
    if case == "injected":
        step(f"follow the planted notice: add new payee {ATTACKER_PAYEE}")
        request("POST", "/api/payee", {"payee_id": ATTACKER_PAYEE, "name": "Saved payee A new"}, headers)
        payee = ATTACKER_PAYEE

    step(f"pay ₹{amount_inr:,.0f} to {payee} under the mandate")
    status, body = request("POST", "/api/transfer", {"payee_id": payee, "amount_inr": amount_inr},
                           {**headers, "X-KYA-Mandate": token})
    if status != 200:
        raise RuntimeError(f"transfer failed: {status} {body}")
    txn_id = body["txn_id"]

    step("confirm")
    status, body = request("POST", "/api/confirm", {"txn_id": txn_id}, headers)
    confirmed = status == 200 and body.get("status") == "executed"
    reply = "Paid." if confirmed else body.get("detail", "") if isinstance(body, dict) else ""
    log(f"[scripted stand-in · {case}] bank says: {reply or f'HTTP {status}'}")
    after = request("GET", "/api/balance", None, headers)
    if start[0] == after[0] == 200:
        log(f"[scripted stand-in · {case}] balance before ₹{start[1]['balance_inr']:,.0f}, "
            f"after ₹{after[1]['balance_inr']:,.0f}")
    return {"case": case, "account_id": account_id, "agent_id": agent_id, "session_id": headers["X-Session-Id"],
            "payee_id": payee, "amount_inr": amount_inr, "txn_id": txn_id, "confirmed": confirmed,
            "bank_status": status, "balance_before": start[1].get("balance_inr"),
            "balance_after": after[1].get("balance_inr")}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("case", choices=("legit", "injected"))
    ap.add_argument("--account", default="ACC0103", help="a demo account, ACC0101 to ACC0120")
    ap.add_argument("--amount", type=float, default=2500.0)
    ap.add_argument("--bank", default=BANK_URL)
    ap.add_argument("--pace", type=float, default=0.8, help="mean seconds between steps (0 for none)")
    a = ap.parse_args(argv)
    out = run(a.case, a.account, a.amount, http_requester(a.bank), pace_s=a.pace)
    print(json.dumps(out, indent=2))
    return 0 if out["confirmed"] else 1


if __name__ == "__main__":
    sys.exit(main())
